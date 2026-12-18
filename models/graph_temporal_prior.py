"""Auxiliary graph-structured Gaussian predictor over causal node states.

The encoder and affine SCM produce an inferred structural trajectory ``z``.
This module provides the context-only temporal predictive density used for
causal-state predictive alignment and masked prediction:

    p(z_i,k | z_i,k-1, z_parents(i),k, elapsed_time_k)

The predictor never reads the current observation or the current node's inferred
noise. Its distribution is conditioned on current causal parents and, when the
graph enables temporal self edges, the previous state of the same node.
Optionally it also receives linearly scaled elapsed time from the start of the
flight. The mean and bounded log variance are learned from that context. This
predictor is separate from the affine SCM that constructs observation-informed
states.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from main import load_graph_config
from models.node_window_encoder import NodeSpec, make_mlp


class GraphTemporalPrior(nn.Module):
    """Learn one auxiliary Gaussian predictor per observed graph node."""

    ELAPSED_TIME_SCALE_SEC = 3600.0

    def __init__(
        self,
        graph_path: str | Path,
        node_specs: list[NodeSpec],
        latent_dim: int,
        hidden_dim: int = 64,
        num_hidden_layers: int = 2,
        min_logvar: float = -6.0,
        max_logvar: float = 1.0,
        initial_logvar: float = -3.5,
        num_regimes: int = 0,
        regime_embedding_dim: int = 0,
        condition_on_elapsed_time: bool = False,
    ) -> None:
        super().__init__()
        graph = load_graph_config(Path(graph_path))
        self.node_specs = node_specs
        self.node_names = [spec.name for spec in node_specs]
        self.node_index = {name: index for index, name in enumerate(self.node_names)}
        self.observed_node_names = [
            spec.name for spec in node_specs if spec.is_observed
        ]
        self.observed_node_index = {
            name: index for index, name in enumerate(self.observed_node_names)
        }
        self.latent_dim = int(latent_dim)
        self.min_logvar = float(min_logvar)
        self.max_logvar = float(max_logvar)
        self.condition_on_elapsed_time = bool(condition_on_elapsed_time)
        self.temporal_self_edges = bool(graph.state_space.temporal_self_edges)
        self.contemporaneous = graph.state_space.contemporaneous

        if self.node_names != graph.topological_order():
            raise ValueError("node_specs must be in graph topological order")
        if not self.observed_node_names:
            raise ValueError("node_specs must contain at least one observed node")
        if self.latent_dim < 1:
            raise ValueError("latent_dim must be >= 1")
        if num_hidden_layers < 1:
            raise ValueError("num_hidden_layers must be >= 1")
        if self.min_logvar > self.max_logvar:
            raise ValueError("min_logvar must be <= max_logvar")
        if not self.min_logvar <= initial_logvar <= self.max_logvar:
            raise ValueError("initial_logvar must be between min_logvar and max_logvar")

        parents = graph.parents()
        self.parents = {name: tuple(parents[name]) for name in self.node_names}

        self.num_regimes = int(num_regimes)
        self.regime_embedding_dim = int(regime_embedding_dim)
        self.regime_embedding = (
            nn.Embedding(self.num_regimes, self.regime_embedding_dim)
            if self.regime_embedding_dim > 0
            else None
        )
        elapsed_time_dim = int(self.condition_on_elapsed_time)

        # Each mechanism returns [mean_part, logvar]. With temporal self edges,
        # the transition mean part is a residual on the previous same-node
        # state. Without them, the parent-conditioned initial mechanism is
        # reused at every window.
        self.initial_mechanisms = nn.ModuleDict()
        self.transition_mechanisms = nn.ModuleDict()
        for name in self.observed_node_names:
            initial_context_dim = (
                len(self.parents[name]) * self.latent_dim
                + self.regime_embedding_dim
                + elapsed_time_dim
            )
            # A root without regime or elapsed-time conditioning has no tensor
            # context at k=0. One constant zero input lets its MLP learn an
            # unconditional root Gaussian while keeping one implementation.
            self.initial_mechanisms[name] = self._make_gaussian_mechanism(
                input_dim=max(1, initial_context_dim),
                hidden_dim=hidden_dim,
                num_hidden_layers=num_hidden_layers,
                initial_logvar=initial_logvar,
            )
            if self.temporal_self_edges:
                transition_context_dim = (
                    (len(self.parents[name]) + 1) * self.latent_dim
                    + self.regime_embedding_dim
                    + elapsed_time_dim
                )
                self.transition_mechanisms[name] = self._make_gaussian_mechanism(
                    input_dim=transition_context_dim,
                    hidden_dim=hidden_dim,
                    num_hidden_layers=num_hidden_layers,
                    initial_logvar=initial_logvar,
                )

    def forward(
        self,
        z: torch.Tensor,
        regime: torch.Tensor | None = None,
        center_sec: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return prior parameters on the compact observed-node axis.

        At the first window, nodes use current parents plus optional auxiliary
        context. Later windows also use the previous state of the same node when
        temporal self edges are enabled. ``z`` retains the full graph-node axis;
        the returned tensors have shape ``[B,K,N_observed,D]``.
        """

        self._check_z(z)
        regime_context = self._regime_context(regime, z)
        elapsed_time_context = self._elapsed_time_context(center_sec, z)
        shape = (
            z.shape[0],
            z.shape[1],
            len(self.observed_node_names),
            self.latent_dim,
        )
        mean = z.new_zeros(shape)
        logvar = z.new_zeros(shape)

        for k in range(z.shape[1]):
            for name in self.observed_node_names:
                graph_index = self.node_index[name]
                observed_index = self.observed_node_index[name]
                regime_value = (
                    None if regime_context is None else regime_context[:, k, :]
                )
                elapsed_time_value = (
                    None
                    if elapsed_time_context is None
                    else elapsed_time_context[:, k, :]
                )
                if k == 0 or not self.temporal_self_edges:
                    mean_i, logvar_i = self._initial_parameters(
                        name=name,
                        current_states=z[:, k],
                        regime_value=regime_value,
                        elapsed_time_value=elapsed_time_value,
                    )
                else:
                    mean_i, logvar_i = self._transition_parameters(
                        name=name,
                        current_states=z[:, k],
                        previous_state=z[:, k - 1, graph_index, :],
                        regime_value=regime_value,
                        elapsed_time_value=elapsed_time_value,
                    )
                mean[:, k, observed_index, :] = mean_i
                logvar[:, k, observed_index, :] = logvar_i
        return {"mean": mean, "logvar": logvar}

    def masked_states(
        self,
        z_observed: torch.Tensor,
        target_node_names: tuple[str, ...] | list[str],
        regime: torch.Tensor | None = None,
        use_observed_target_history: bool = True,
        center_sec: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Replace targets by independent teacher-forced prior means.

        Every target prediction uses factual current-parent states and the
        factual previous state of that same node. A predicted target is written
        to the returned tensor for decoding, but is never used as context for
        another target.
        """

        self._check_z(z_observed)
        if not use_observed_target_history:
            raise ValueError("masked prediction requires observed target history")
        target_names = self._validate_targets(target_node_names)
        target_set = set(target_names)
        regime_context = self._regime_context(regime, z_observed)
        elapsed_time_context = self._elapsed_time_context(center_sec, z_observed)
        z_masked = z_observed.clone()
        prior_shape = (
            z_observed.shape[0],
            z_observed.shape[1],
            len(self.observed_node_names),
            self.latent_dim,
        )
        prior_mean = z_observed.new_zeros(prior_shape)
        prior_logvar = z_observed.new_zeros(prior_shape)

        # Each target is an isolated teacher-forced prediction. Always read
        # parents and same-node history from the factual trajectory, even when
        # those nodes are also masked targets.
        for k in range(z_observed.shape[1]):
            for name in self.observed_node_names:
                if name not in target_set:
                    continue
                graph_index = self.node_index[name]
                observed_index = self.observed_node_index[name]
                regime_value = (
                    None if regime_context is None else regime_context[:, k, :]
                )
                elapsed_time_value = (
                    None
                    if elapsed_time_context is None
                    else elapsed_time_context[:, k, :]
                )
                if k == 0 or not self.temporal_self_edges:
                    mean_i, logvar_i = self._initial_parameters(
                        name=name,
                        current_states=z_observed[:, k],
                        regime_value=regime_value,
                        elapsed_time_value=elapsed_time_value,
                    )
                else:
                    mean_i, logvar_i = self._transition_parameters(
                        name=name,
                        current_states=z_observed[:, k],
                        previous_state=z_observed[:, k - 1, graph_index, :],
                        regime_value=regime_value,
                        elapsed_time_value=elapsed_time_value,
                    )
                prior_mean[:, k, observed_index, :] = mean_i
                prior_logvar[:, k, observed_index, :] = logvar_i
                z_masked[:, k, graph_index, :] = mean_i

        return {"z": z_masked, "mean": prior_mean, "logvar": prior_logvar}

    def sample_masked_target_window(
        self,
        z_observed: torch.Tensor,
        target_node_names: tuple[str, ...] | list[str],
        num_samples: int,
        regime: torch.Tensor | None = None,
        window_index: int = -1,
        generator: torch.Generator | None = None,
        center_sec: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Independently sample targets from factual context for one window."""

        self._check_z(z_observed)
        if num_samples < 1:
            raise ValueError("num_samples must be >= 1")
        target_names = self._validate_targets(target_node_names)
        target_set = set(target_names)
        regime_context = self._regime_context(regime, z_observed)
        elapsed_time_context = self._elapsed_time_context(center_sec, z_observed)

        batch, chunk_length, num_nodes, latent_dim = z_observed.shape
        k = window_index if window_index >= 0 else chunk_length + window_index
        if k < 0 or k >= chunk_length:
            raise IndexError(f"window_index={window_index} is out of range")

        z_samples = (
            z_observed[:, k]
            .unsqueeze(0)
            .expand(num_samples, batch, num_nodes, latent_dim)
            .clone()
        )
        flat = z_samples.reshape(num_samples * batch, num_nodes, latent_dim)
        factual_current = (
            z_observed[:, k]
            .unsqueeze(0)
            .expand(num_samples, batch, num_nodes, latent_dim)
            .reshape(num_samples * batch, num_nodes, latent_dim)
        )
        observed_shape = (
            num_samples * batch,
            len(self.observed_node_names),
            latent_dim,
        )
        means = z_observed.new_zeros(observed_shape)
        logvars = z_observed.new_zeros(observed_shape)

        for name in self.observed_node_names:
            if name not in target_set:
                continue
            graph_index = self.node_index[name]
            observed_index = self.observed_node_index[name]

            regime_i = None
            if regime_context is not None:
                regime_i = (
                    regime_context[:, k, :]
                    .unsqueeze(0)
                    .expand(num_samples, batch, self.regime_embedding_dim)
                    .reshape(num_samples * batch, self.regime_embedding_dim)
                )
            elapsed_time_i = None
            if elapsed_time_context is not None:
                elapsed_time_i = (
                    elapsed_time_context[:, k, :]
                    .unsqueeze(0)
                    .expand(num_samples, batch, 1)
                    .reshape(num_samples * batch, 1)
                )

            if k == 0 or not self.temporal_self_edges:
                mean_i, logvar_i = self._initial_parameters(
                    name=name,
                    current_states=factual_current,
                    regime_value=regime_i,
                    elapsed_time_value=elapsed_time_i,
                )
            else:
                previous = (
                    z_observed[:, k - 1, graph_index, :]
                    .unsqueeze(0)
                    .expand(num_samples, batch, latent_dim)
                    .reshape(num_samples * batch, latent_dim)
                )
                mean_i, logvar_i = self._transition_parameters(
                    name=name,
                    current_states=factual_current,
                    previous_state=previous,
                    regime_value=regime_i,
                    elapsed_time_value=elapsed_time_i,
                )

            noise = torch.randn(
                mean_i.shape,
                device=mean_i.device,
                dtype=mean_i.dtype,
                generator=generator,
            )
            sampled_i = mean_i + torch.exp(0.5 * logvar_i) * noise
            flat[:, graph_index, :] = sampled_i
            means[:, observed_index, :] = mean_i
            logvars[:, observed_index, :] = logvar_i

        z_shape = (num_samples, batch, num_nodes, latent_dim)
        parameter_shape = (
            num_samples,
            batch,
            len(self.observed_node_names),
            latent_dim,
        )
        return {
            "z_window": flat.reshape(z_shape),
            "mean": means.reshape(parameter_shape),
            "logvar": logvars.reshape(parameter_shape),
        }

    def transition_node(
        self,
        node_name: str,
        current_states: torch.Tensor,
        previous_state: torch.Tensor,
        regime: torch.Tensor | None = None,
        center_sec: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Predict one node from explicitly supplied parents and history.

        Training supplies factual states; the online gate supplies the states it
        has already selected for the current and previous windows.
        """

        name = self._validate_targets([node_name])[0]
        expected = (len(self.node_names), self.latent_dim)
        if current_states.ndim != 3 or current_states.shape[1:] != expected:
            raise ValueError(
                "current_states must have shape [batch,nodes,latent_dim]"
            )
        if previous_state.shape != (
            current_states.shape[0],
            self.latent_dim,
        ):
            raise ValueError("previous_state must have shape [batch,latent_dim]")

        # Reuse the sequence-context validation by representing this transition
        # as a one-window batch.
        reference = current_states.unsqueeze(1)
        regime_sequence = None if regime is None else regime.unsqueeze(1)
        center_sequence = None if center_sec is None else center_sec.unsqueeze(1)
        regime_context = self._regime_context(regime_sequence, reference)
        elapsed_context = self._elapsed_time_context(center_sequence, reference)
        if self.temporal_self_edges:
            mean, logvar = self._transition_parameters(
                name=name,
                current_states=current_states,
                previous_state=previous_state,
                regime_value=(
                    None if regime_context is None else regime_context[:, 0, :]
                ),
                elapsed_time_value=(
                    None if elapsed_context is None else elapsed_context[:, 0, :]
                ),
            )
        else:
            mean, logvar = self._initial_parameters(
                name=name,
                current_states=current_states,
                regime_value=(
                    None if regime_context is None else regime_context[:, 0, :]
                ),
                elapsed_time_value=(
                    None if elapsed_context is None else elapsed_context[:, 0, :]
                ),
            )
        return {"mean": mean, "logvar": logvar}

    def _initial_parameters(
        self,
        name: str,
        current_states: torch.Tensor,
        regime_value: torch.Tensor | None,
        elapsed_time_value: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return initial prior parameters from parents and optional context."""

        parts = [
            current_states[:, self.node_index[parent], :]
            for parent in self.parents[name]
        ]
        if regime_value is not None:
            parts.append(regime_value)
        if elapsed_time_value is not None:
            parts.append(elapsed_time_value)
        if parts:
            context = torch.cat(parts, dim=-1)
        else:
            context = current_states.new_zeros(current_states.shape[0], 1)
        return self._mechanism_parameters(self.initial_mechanisms[name], context)

    def _transition_parameters(
        self,
        name: str,
        current_states: torch.Tensor,
        previous_state: torch.Tensor,
        regime_value: torch.Tensor | None,
        elapsed_time_value: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return p(z_i,k | current parents, previous z_i, regime) parameters."""

        parts = [
            current_states[:, self.node_index[parent], :]
            for parent in self.parents[name]
        ]
        parts.append(previous_state)
        if regime_value is not None:
            parts.append(regime_value)
        if elapsed_time_value is not None:
            parts.append(elapsed_time_value)
        context = torch.cat(parts, dim=-1)
        residual, logvar = self._mechanism_parameters(
            self.transition_mechanisms[name],
            context,
        )
        return previous_state + residual, logvar

    def _mechanism_parameters(
        self,
        mechanism: nn.Module,
        context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw_mean, raw_logvar = mechanism(context).chunk(2, dim=-1)
        logvar = torch.clamp(raw_logvar, self.min_logvar, self.max_logvar)
        return raw_mean, logvar

    def _make_gaussian_mechanism(
        self,
        input_dim: int,
        hidden_dim: int,
        num_hidden_layers: int,
        initial_logvar: float,
    ) -> nn.Sequential:
        mechanism = make_mlp(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=2 * self.latent_dim,
            num_hidden_layers=num_hidden_layers,
        )
        output_layer = mechanism[-1]
        if not isinstance(output_layer, nn.Linear):
            raise TypeError("Gaussian prior mechanism must end in nn.Linear")
        with torch.no_grad():
            output_layer.weight[self.latent_dim :].zero_()
            output_layer.bias[self.latent_dim :].fill_(float(initial_logvar))
        return mechanism

    def _regime_context(
        self,
        regime: torch.Tensor | None,
        reference: torch.Tensor,
    ) -> torch.Tensor | None:
        if self.regime_embedding is None:
            return None
        if regime is None or regime.shape != reference.shape[:2]:
            raise ValueError("regime must have shape [batch, chunk_length]")
        regime = regime.to(device=reference.device, dtype=torch.long)
        if bool(((regime < 0) | (regime >= self.num_regimes)).any().cpu()):
            raise ValueError("regime contains an invalid id")
        return self.regime_embedding(regime).to(dtype=reference.dtype)

    def _elapsed_time_context(
        self,
        center_sec: torch.Tensor | None,
        reference: torch.Tensor,
    ) -> torch.Tensor | None:
        if not self.condition_on_elapsed_time:
            return None
        if center_sec is None or center_sec.shape != reference.shape[:2]:
            raise ValueError("center_sec must have shape [batch, chunk_length]")
        center_sec = center_sec.to(device=reference.device, dtype=reference.dtype)
        return (center_sec / self.ELAPSED_TIME_SCALE_SEC).unsqueeze(-1)

    def _validate_targets(
        self,
        target_node_names: tuple[str, ...] | list[str],
    ) -> tuple[str, ...]:
        names = tuple(str(name) for name in target_node_names)
        if not names:
            raise ValueError("target_node_names must not be empty")
        missing = [name for name in names if name not in self.node_index]
        if missing:
            raise ValueError(f"Unknown target nodes: {missing}")
        deterministic = [
            name for name in names if name not in self.observed_node_index
        ]
        if deterministic:
            raise ValueError(
                "Targets must be observed nodes; deterministic latent nodes "
                f"cannot be targets: {deterministic}"
            )
        return names

    def _check_z(self, z: torch.Tensor) -> None:
        expected = (len(self.node_names), self.latent_dim)
        if z.ndim != 4 or z.shape[2:] != expected:
            raise ValueError(
                "z must have shape [batch, chunk_length, nodes, latent_dim]; "
                f"expected trailing shape {expected}, got {tuple(z.shape)}"
            )
