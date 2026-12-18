"""Structural mechanisms for the direct-noise state-space model.

The active direction is

    epsilon_i,k -> z_i,k              (observed nodes)
    parents_i,k -> z_i,k              (deterministic latent nodes)

where each node uses only its current causal parents and, when globally enabled,
its own previous state. Windows are processed chronologically and nodes
topologically, so this module is the only place where node information is mixed.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from main import load_graph_config
from models.node_window_encoder import NodeSpec, make_mlp


class AffineSCMFlow(nn.Module):
    """Map observed-node noise to all graph-structured causal states."""

    def __init__(
        self,
        graph_path: str | Path,
        node_specs: list[NodeSpec],
        latent_dim: int,
        hidden_dim: int = 64,
        min_scale: float = 1e-4,
        num_hidden_layers: int = 2,
        num_regimes: int = 0,
        regime_embedding_dim: int = 0,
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
        self.deterministic_node_names = [
            spec.name for spec in node_specs if not spec.is_observed
        ]
        self.node_kinds = {spec.name: spec.kind for spec in node_specs}
        self.latent_dim = int(latent_dim)
        self.temporal_self_edges = graph.state_space.temporal_self_edges
        self.contemporaneous = graph.state_space.contemporaneous

        if not node_specs:
            raise ValueError("node_specs must not be empty")
        if self.latent_dim < 1:
            raise ValueError("latent_dim must be >= 1")
        if min_scale <= 0:
            raise ValueError("min_scale must be > 0")
        if num_hidden_layers < 1:
            raise ValueError("num_hidden_layers must be >= 1")
        if self.node_names != graph.topological_order():
            raise ValueError("node_specs must be in graph topological order")
        for graph_index, spec in enumerate(node_specs):
            if spec.graph_index is not None and spec.graph_index != graph_index:
                raise ValueError(
                    f"NodeSpec {spec.name!r} has graph_index={spec.graph_index}, "
                    f"expected {graph_index}"
                )
            expected_observed_index = self.observed_node_index.get(spec.name)
            if (
                spec.observed_index is not None
                and spec.observed_index != expected_observed_index
            ):
                raise ValueError(
                    f"NodeSpec {spec.name!r} has observed_index={spec.observed_index}, "
                    f"expected {expected_observed_index}"
                )

        parents = graph.parents()
        self.parents = {name: tuple(parents[name]) for name in self.node_names}

        self.num_regimes = int(num_regimes)
        self.regime_embedding_dim = int(regime_embedding_dim)
        if self.regime_embedding_dim > 0 and self.num_regimes < 1:
            raise ValueError("num_regimes must be >= 1 when regimes are enabled")
        self.regime_embedding = (
            nn.Embedding(self.num_regimes, self.regime_embedding_dim)
            if self.regime_embedding_dim > 0
            else None
        )

        # Keep the existing observed-node dictionary and parameter names.
        self.initial_mechanisms = nn.ModuleDict()
        self.transition_mechanisms = nn.ModuleDict()
        self.initial_deterministic_mechanisms = nn.ModuleDict()
        self.transition_deterministic_mechanisms = nn.ModuleDict()
        for spec in node_specs:
            name = spec.name
            parent_dim = len(self.parents[name]) * self.latent_dim
            initial_context_dim = parent_dim + self.regime_embedding_dim
            transition_context_dim = initial_context_dim + self.latent_dim
            if spec.is_observed:
                self.initial_mechanisms[name] = AffineMechanism(
                    context_dim=initial_context_dim,
                    latent_dim=self.latent_dim,
                    hidden_dim=hidden_dim,
                    min_scale=min_scale,
                    num_hidden_layers=num_hidden_layers,
                )
                if self.temporal_self_edges:
                    self.transition_mechanisms[name] = AffineMechanism(
                        context_dim=transition_context_dim,
                        latent_dim=self.latent_dim,
                        hidden_dim=hidden_dim,
                        min_scale=min_scale,
                        num_hidden_layers=num_hidden_layers,
                    )
            else:
                self.initial_deterministic_mechanisms[name] = (
                    DeterministicMechanism(
                        context_dim=initial_context_dim,
                        latent_dim=self.latent_dim,
                        hidden_dim=hidden_dim,
                        num_hidden_layers=num_hidden_layers,
                    )
                )
                if self.temporal_self_edges:
                    self.transition_deterministic_mechanisms[name] = (
                        DeterministicMechanism(
                            context_dim=transition_context_dim,
                            latent_dim=self.latent_dim,
                            hidden_dim=hidden_dim,
                            num_hidden_layers=num_hidden_layers,
                        )
                    )

    def forward_from_epsilon(
        self,
        epsilon: torch.Tensor,
        regime: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Generate ``z`` in chronological and topological order.

        ``epsilon`` has shape ``[B,K,N_observed,D]`` and the returned ``z`` has
        shape ``[B,K,N_all,D]``.  When temporal self-edges are enabled and
        ``initial_state`` is supplied with shape ``[B,N_all,D]``, its state is
        used as the predecessor of the first provided window.
        """

        self._check_epsilon(epsilon)
        self._check_initial_state(initial_state, epsilon)
        regime_context = self._regime_context(regime, epsilon)

        z = epsilon.new_empty(
            epsilon.shape[0],
            epsilon.shape[1],
            len(self.node_names),
            self.latent_dim,
        )
        loc = torch.empty_like(epsilon)
        scale = torch.empty_like(epsilon)
        log_abs_det = epsilon.new_zeros(epsilon.shape[:3])

        for k in range(epsilon.shape[1]):
            for graph_index, name in enumerate(self.node_names):
                is_transition = self._is_transition(k, initial_state)
                context = self._forward_context(
                    z=z,
                    k=k,
                    name=name,
                    regime_context=regime_context,
                    initial_state=initial_state,
                )
                if name in self.observed_node_index:
                    observed_index = self.observed_node_index[name]
                    mechanism = (
                        self.transition_mechanisms[name]
                        if is_transition
                        else self.initial_mechanisms[name]
                    )
                    z_i, logdet_i, loc_i, scale_i = mechanism.forward_from_epsilon(
                        epsilon[:, k, observed_index, :],
                        context,
                    )
                    loc[:, k, observed_index, :] = loc_i
                    scale[:, k, observed_index, :] = scale_i
                    log_abs_det[:, k, observed_index] = logdet_i
                else:
                    mechanism = (
                        self.transition_deterministic_mechanisms[name]
                        if is_transition
                        else self.initial_deterministic_mechanisms[name]
                    )
                    z_i = mechanism(context)
                z[:, k, graph_index, :] = z_i

        return {
            "z": z,
            "loc": loc,
            "scale": scale,
            "log_abs_det": log_abs_det,
        }

    def transition_node(
        self,
        node_name: str,
        epsilon: torch.Tensor,
        current_states: torch.Tensor,
        previous_state: torch.Tensor,
        regime: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Advance one node from an explicitly supplied causal context.

        The online filter calls this in topological order. ``current_states``
        therefore contains the states already selected for this window, while
        ``previous_state`` is the selected state of this node from the previous
        window. Keeping the context explicit lets the structural and predictive
        candidates see exactly the same parents and history before gating.
        """

        if node_name not in self.node_index:
            raise ValueError(f"Unknown node {node_name!r}")
        if node_name not in self.observed_node_index:
            raise ValueError(
                f"Node {node_name!r} is deterministic; use "
                "transition_deterministic_node()"
            )
        batch = epsilon.shape[0] if epsilon.ndim == 2 else -1
        expected_states = (batch, len(self.node_names), self.latent_dim)
        if epsilon.ndim != 2 or epsilon.shape[1] != self.latent_dim:
            raise ValueError(
                f"epsilon must have shape [batch, {self.latent_dim}], "
                f"got {tuple(epsilon.shape)}"
            )
        if current_states.shape != expected_states:
            raise ValueError(
                f"current_states must have shape {expected_states}, "
                f"got {tuple(current_states.shape)}"
            )
        if previous_state.shape != epsilon.shape:
            raise ValueError(
                "previous_state must have the same [batch, latent_dim] shape as epsilon"
            )

        parts = [
            current_states[:, self.node_index[parent], :]
            for parent in self.parents[node_name]
        ]
        if self.temporal_self_edges:
            parts.append(previous_state)
        if self.regime_embedding is not None:
            if regime is None or regime.shape != (batch,):
                raise ValueError("regime must have shape [batch]")
            regime = regime.to(device=epsilon.device, dtype=torch.long)
            if bool(((regime < 0) | (regime >= self.num_regimes)).any().cpu()):
                raise ValueError("regime contains an invalid id")
            parts.append(self.regime_embedding(regime).to(dtype=epsilon.dtype))

        context = concat_context(parts, epsilon)
        mechanism = (
            self.transition_mechanisms[node_name]
            if self.temporal_self_edges
            else self.initial_mechanisms[node_name]
        )
        z, log_abs_det, loc, scale = mechanism.forward_from_epsilon(epsilon, context)
        return {
            "z": z,
            "loc": loc,
            "scale": scale,
            "log_abs_det": log_abs_det,
        }

    def transition_deterministic_node(
        self,
        node_name: str,
        current_states: torch.Tensor,
        previous_state: torch.Tensor,
        regime: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Advance one deterministic latent node in an online rollout."""

        if node_name not in self.node_index:
            raise ValueError(f"Unknown node {node_name!r}")
        if node_name in self.observed_node_index:
            raise ValueError(
                f"Node {node_name!r} is observed; use transition_node()"
            )
        if current_states.ndim != 3:
            raise ValueError(
                "current_states must have shape [batch, nodes, latent_dim]"
            )
        batch = current_states.shape[0]
        expected_states = (batch, len(self.node_names), self.latent_dim)
        if current_states.shape != expected_states:
            raise ValueError(
                f"current_states must have shape {expected_states}, "
                f"got {tuple(current_states.shape)}"
            )
        expected_previous = (batch, self.latent_dim)
        if previous_state.shape != expected_previous:
            raise ValueError(
                f"previous_state must have shape {expected_previous}, "
                f"got {tuple(previous_state.shape)}"
            )

        parts = [
            current_states[:, self.node_index[parent], :]
            for parent in self.parents[node_name]
        ]
        if self.temporal_self_edges:
            parts.append(previous_state)
        if self.regime_embedding is not None:
            if regime is None or regime.shape != (batch,):
                raise ValueError("regime must have shape [batch]")
            regime = regime.to(device=current_states.device, dtype=torch.long)
            if bool(((regime < 0) | (regime >= self.num_regimes)).any().cpu()):
                raise ValueError("regime contains an invalid id")
            parts.append(
                self.regime_embedding(regime).to(dtype=current_states.dtype)
            )

        context = concat_context(parts, current_states)
        mechanism = (
            self.transition_deterministic_mechanisms[node_name]
            if self.temporal_self_edges
            else self.initial_deterministic_mechanisms[node_name]
        )
        return {"z": mechanism(context)}

    def inverse(
        self,
        z: torch.Tensor,
        regime: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Recover observed-node noise from a complete causal trajectory.

        Training does not use this method: the direct-noise encoder already
        infers epsilon. Deterministic latent states are context only and have no
        inverse or log-determinant entry.
        """

        self._check_z(z)
        self._check_initial_state(initial_state, z)
        regime_context = self._regime_context(regime, z)
        observed_shape = (
            z.shape[0],
            z.shape[1],
            len(self.observed_node_names),
            self.latent_dim,
        )
        epsilon = z.new_empty(observed_shape)
        loc = z.new_empty(observed_shape)
        scale = z.new_empty(observed_shape)
        log_abs_det = z.new_zeros(observed_shape[:3])

        for k in range(z.shape[1]):
            for name in self.observed_node_names:
                graph_index = self.node_index[name]
                observed_index = self.observed_node_index[name]
                parts = [
                    z[:, k, self.node_index[parent], :]
                    for parent in self.parents[name]
                ]
                is_transition = self._is_transition(k, initial_state)
                if self.temporal_self_edges and k > 0:
                    parts.append(z[:, k - 1, graph_index, :])
                elif self.temporal_self_edges and initial_state is not None:
                    parts.append(initial_state[:, graph_index, :])
                if regime_context is not None:
                    parts.append(regime_context[:, k, :])
                context = concat_context(parts, z)
                mechanism = (
                    self.transition_mechanisms[name]
                    if is_transition
                    else self.initial_mechanisms[name]
                )
                eps_i, logdet_i, loc_i, scale_i = mechanism.inverse(
                    z[:, k, graph_index, :],
                    context,
                )
                epsilon[:, k, observed_index, :] = eps_i
                loc[:, k, observed_index, :] = loc_i
                scale[:, k, observed_index, :] = scale_i
                log_abs_det[:, k, observed_index] = logdet_i

        return {
            "epsilon": epsilon,
            "loc": loc,
            "scale": scale,
            "log_abs_det": log_abs_det,
        }

    def _forward_context(
        self,
        z: torch.Tensor,
        k: int,
        name: str,
        regime_context: torch.Tensor | None,
        initial_state: torch.Tensor | None,
    ) -> torch.Tensor:
        parts = [
            z[:, k, self.node_index[parent], :] for parent in self.parents[name]
        ]
        if self.temporal_self_edges and k > 0:
            parts.append(z[:, k - 1, self.node_index[name], :])
        elif self.temporal_self_edges and initial_state is not None:
            parts.append(initial_state[:, self.node_index[name], :])
        if regime_context is not None:
            parts.append(regime_context[:, k, :])
        return concat_context(parts, z)

    def _is_transition(
        self,
        k: int,
        initial_state: torch.Tensor | None,
    ) -> bool:
        return self.temporal_self_edges and (k > 0 or initial_state is not None)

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

    def _check_epsilon(self, epsilon: torch.Tensor) -> None:
        expected = (len(self.observed_node_names), self.latent_dim)
        if epsilon.ndim != 4 or epsilon.shape[2:] != expected:
            raise ValueError(
                "epsilon must have shape "
                "[batch, chunk_length, observed_nodes, latent_dim]; "
                f"expected trailing shape {expected}, got {tuple(epsilon.shape)}"
            )

    def _check_z(self, z: torch.Tensor) -> None:
        expected = (len(self.node_names), self.latent_dim)
        if z.ndim != 4 or z.shape[2:] != expected:
            raise ValueError(
                "z must have shape [batch, chunk_length, all_nodes, latent_dim]; "
                f"expected trailing shape {expected}, got {tuple(z.shape)}"
            )

    def _check_initial_state(
        self,
        initial_state: torch.Tensor | None,
        reference: torch.Tensor,
    ) -> None:
        if initial_state is None:
            return
        expected = (reference.shape[0], len(self.node_names), self.latent_dim)
        if initial_state.shape != expected:
            raise ValueError(
                f"initial_state must have shape {expected}, got {tuple(initial_state.shape)}"
            )


class AffineMechanism(nn.Module):
    """One diagonal affine structural equation conditioned on causal context."""

    def __init__(
        self,
        context_dim: int,
        latent_dim: int,
        hidden_dim: int,
        min_scale: float,
        num_hidden_layers: int = 2,
    ) -> None:
        super().__init__()
        self.context_dim = int(context_dim)
        self.latent_dim = int(latent_dim)
        self.min_scale = float(min_scale)
        self.net = make_mlp(
            input_dim=max(1, self.context_dim),
            hidden_dim=hidden_dim,
            output_dim=2 * self.latent_dim,
            num_hidden_layers=num_hidden_layers,
        )

    def forward_from_epsilon(
        self,
        epsilon: torch.Tensor,
        context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        loc, scale = self._flow_parameters(context)
        z = loc + scale * epsilon
        return z, torch.log(scale).sum(dim=-1), loc, scale

    def inverse(
        self,
        z: torch.Tensor,
        context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        loc, scale = self._flow_parameters(context)
        epsilon = (z - loc) / scale
        return epsilon, -torch.log(scale).sum(dim=-1), loc, scale

    def _flow_parameters(
        self,
        context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.context_dim == 0:
            context = context.new_zeros(context.shape[0], 1)
        loc, raw_scale = self.net(context).chunk(2, dim=-1)
        return loc, F.softplus(raw_scale) + self.min_scale


class DeterministicMechanism(nn.Module):
    """One learned deterministic structural equation."""

    def __init__(
        self,
        context_dim: int,
        latent_dim: int,
        hidden_dim: int,
        num_hidden_layers: int = 2,
    ) -> None:
        super().__init__()
        self.context_dim = int(context_dim)
        self.net = make_mlp(
            input_dim=max(1, self.context_dim),
            hidden_dim=hidden_dim,
            output_dim=int(latent_dim),
            num_hidden_layers=num_hidden_layers,
        )

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        if self.context_dim == 0:
            context = context.new_zeros(context.shape[0], 1)
        return self.net(context)


def concat_context(parts: list[torch.Tensor], reference: torch.Tensor) -> torch.Tensor:
    """Concatenate context values or return a correctly placed empty tensor."""

    if parts:
        return torch.cat(parts, dim=-1)
    return reference.new_empty(reference.shape[0], 0)
