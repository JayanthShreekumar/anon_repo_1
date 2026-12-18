"""Stateful node-wise masked reconstruction for validation and testing.

Training uses configured temporal chunks. This evaluation module does not. It
processes one rolling raw-data window at a time. Validation is teacher forced;
gated testing carries the previous selected causal state between windows:

    first window -> encode epsilon -> SCM forward -> initialize causal state
    later window -> visit nodes in topological order
                 -> recompute deterministic latent nodes from selected parents
                 -> construct F_psi and p_lambda candidates for masked observations
                 -> unmasked observations select F_psi
                 -> masked observations select F_psi unless the median
                    normalized-CRPS window gate trips
                 -> pass the selected state to children and the next window

When windows overlap, the full reconstruction is returned for display, but
validation thresholds use only the newly arrived tail. This prevents one
physical sample from being counted repeatedly in aggregate CRPS.

Two temporal facts are important:

1. Validation uses observed states so every node's masked score is isolated
   from other nodes' prediction error. Gated testing instead carries the selected
   state: an accepted F_psi state or a rejected measurement's p_lambda mean.
2. The affine SCM does not receive ``delta_t``. Evaluation is therefore locked
   to the transition stride embedded in the training checkpoint.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data import WRStateSpaceDataset, WRStreamingWindowDataset
from data.wr_state_space_dataset import REGIME_TO_ID
from losses import sample_crps
from main import load_toml_config
from models import load_node_specs
from utils.checkpointing import load_checkpoint_config
from utils.numerical_checks import assert_finite, numerical_context
from utils.training import choose_device, config_to_jsonable, set_seed
from utils.wr_scm_flow_setup import (
    create_model_modules,
    resolve_masked_reconstruction_targets,
)


DEFAULT_INTERVAL_LEVELS = (0.1, 0.5, 0.9)
CALIBRATION_MODE = "nodewise_teacher_forced_streaming_v5"
CALIBRATION_CONTEXT = "isolated_observed_parents_and_history"
CALIBRATION_STATISTIC = "per_channel_new_tail_median_scale_normalized_crps"
ALERT_CALIBRATION_STATISTIC = "per_channel_new_tail_sample_crps"
CRPS_NORMALIZATION = "mc_predictive_population_std"
PREDICTIVE_SCALE_FLOOR_FRACTION = 1e-6
LIVE_GATE_RULE = "median_new_tail_normalized_crps_gte_window_gate_threshold"


class MaskedReconstructionEvaluator:
    """Load one checkpoint and evaluate its stateful masked distribution.

    The evaluator owns the encoder, affine SCM, temporal prior, and decoder in
    evaluation mode. Validation and gated testing share normalization,
    sampling, decoding, and CRPS logic; gated state additionally passes through
    the anomaly gate.

    Squared errors are checked by the whole-file RMSE scorer. The CRPS-only
    calibration and anomaly paths do not require that statistic.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        config_path: str | Path | None = None,
        device: str | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        checkpoint = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        self.config = load_checkpoint_config(checkpoint, config_path)
        self.config_path = self.config.graph_path
        self.device = choose_device(self.config.device if device is None else device)
        set_seed(self.config.seed, deterministic=self.config.deterministic)
        self.transition_stride_seconds = self.config.stride_seconds
        self.transition_stride_samples = int(round(self.config.stride_seconds * self.config.sample_rate_hz))

        if not self.config.masked_reconstruction_enabled:
            raise ValueError(
                "model.masked_reconstruction.enabled must be true for masked CRPS evaluation"
            )
        if not self.config.masked_reconstruction_use_observed_target_history:
            raise ValueError(
                "Stateful masked CRPS requires "
                "model.masked_reconstruction.use_observed_target_history=true"
            )

        # Recover channel order and normalization from training files only.
        # Evaluation files never contribute to these statistics.
        self.train_dataset = WRStateSpaceDataset(
            data_dir=self.config.data_dir,
            boundaries_csv=self.config.boundaries_csv,
            split=self.config.train_split,
            sample_rate_hz=self.config.sample_rate_hz,
            window_seconds=self.config.window_seconds,
            stride_seconds=self.config.stride_seconds,
            chunk_length=self.config.chunk_length,
            regular_chunk_stride=self.config.regular_chunk_stride,
            transition_chunk_stride=self.config.transition_chunk_stride,
            oversample_transitions=False,
            graph_config=self.config.graph_path,
            normalize=self.config.normalize,
        )
        if self.train_dataset.stride_samples != self.transition_stride_samples:
            raise ValueError(
                "Training dataset stride does not match checkpoint stride"
            )
        self.channels = tuple(self.train_dataset.channels)
        self.node_specs = load_node_specs(self.config.graph_path, list(self.channels))
        (
            self.target_node_names,
            self.target_channel_indices,
        ) = resolve_masked_reconstruction_targets(self.config, self.node_specs)
        self.target_channel_names = tuple(
            self.channels[index] for index in self.target_channel_indices
        )

        (
            self.encoder,
            self.affine_scm_flow,
            self.temporal_prior,
            self.decoder,
        ) = create_model_modules(
            config=self.config,
            node_specs=self.node_specs,
            n_channels=len(self.channels),
            window_samples=self.train_dataset.window_samples,
            num_regimes=len(REGIME_TO_ID),
            device=self.device,
        )
        self._load_checkpoint_weights(checkpoint)
        self.encoder.eval()
        self.affine_scm_flow.eval()
        self.temporal_prior.eval()
        self.decoder.eval()

        # Boundaries are read once and looked up by filename stem when each file
        # dataset is created. They are harmless when SCM regime conditioning is
        # disabled and mandatory when it is enabled.
        self.boundaries = pd.read_csv(self.config.boundaries_csv).set_index("run_id")
        if self.boundaries.index.has_duplicates:
            raise ValueError("Boundary CSV contains duplicate run_id values")

    @classmethod
    def from_experiment(cls, experiment) -> "MaskedReconstructionEvaluator":
        """Build an evaluator around the models already owned by a trainer.

        Epoch-level streaming validation must evaluate the exact in-memory
        weights produced by that epoch. Reloading ``checkpoint_last.pt`` would
        produce the same weights, but it would also reconstruct the training
        dataset and recompute its normalization statistics after every epoch.
        This constructor reuses the experiment's train dataset, graph mapping,
        and model modules instead.

        The referenced modules are placed in evaluation mode by the split
        evaluator. The next training epoch restores the correct train/frozen
        modes through the existing curriculum setup.
        """

        experiment.require_ready()
        assert load_toml_config(experiment.config.graph_path) == experiment.raw_config, "Training TOML changed during the run"
        if not experiment.config.masked_reconstruction_enabled:
            raise ValueError(
                "model.masked_reconstruction.enabled must be true for masked CRPS evaluation"
            )
        if not experiment.config.masked_reconstruction_use_observed_target_history:
            raise ValueError(
                "Stateful masked CRPS requires "
                "model.masked_reconstruction.use_observed_target_history=true"
            )
        assert experiment.encoder is not None
        assert experiment.affine_scm_flow is not None
        assert experiment.temporal_prior is not None
        assert experiment.decoder is not None

        self = cls.__new__(cls)
        self.config_path = Path(experiment.config.graph_path)
        self.checkpoint_path = None
        self.config = experiment.config
        self.device = experiment.device
        self.train_dataset = experiment.loaders[self.config.train_split].dataset
        self.transition_stride_samples = int(self.train_dataset.stride_samples)
        self.transition_stride_seconds = float(
            self.transition_stride_samples / self.config.sample_rate_hz
        )
        self.channels = tuple(self.train_dataset.channels)
        self.node_specs = experiment.node_specs
        (
            self.target_node_names,
            self.target_channel_indices,
        ) = resolve_masked_reconstruction_targets(self.config, self.node_specs)
        self.target_channel_names = tuple(
            self.channels[index] for index in self.target_channel_indices
        )
        self.encoder = experiment.encoder
        self.affine_scm_flow = experiment.affine_scm_flow
        self.temporal_prior = experiment.temporal_prior
        self.decoder = experiment.decoder
        self.boundaries = pd.read_csv(self.config.boundaries_csv).set_index("run_id")
        if self.boundaries.index.has_duplicates:
            raise ValueError("Boundary CSV contains duplicate run_id values")
        return self

    def _load_checkpoint_weights(self, checkpoint: Mapping) -> None:
        """Load model weights without constructing optimizer/training state."""
        required = ("encoder", "affine_scm_flow", "temporal_prior", "decoder")
        missing = [name for name in required if name not in checkpoint]
        if missing:
            raise ValueError(f"Checkpoint is missing model states: {missing}")
        self.encoder.load_state_dict(checkpoint["encoder"])
        self.affine_scm_flow.load_state_dict(checkpoint["affine_scm_flow"])
        self.temporal_prior.load_state_dict(checkpoint["temporal_prior"])
        self.decoder.load_state_dict(checkpoint["decoder"])

    def make_streaming_dataset(
        self,
        file_path: str | Path,
        streaming_stride_samples: int,
    ) -> WRStreamingWindowDataset:
        """Build individual chronological windows for one complete file."""

        file_path = Path(file_path)
        boundary = (
            self.boundaries.loc[file_path.stem]
            if file_path.stem in self.boundaries.index
            else None
        )
        return WRStreamingWindowDataset(
            file_path=file_path,
            channels=self.channels,
            channel_mean=self.train_dataset.mean,
            channel_std=self.train_dataset.std,
            sample_rate_hz=self.config.sample_rate_hz,
            window_samples=self.train_dataset.window_samples,
            streaming_stride_samples=streaming_stride_samples,
            normalize=self.config.normalize,
            boundary=boundary,
            require_regime=self.config.scm_condition_on_regime,
        )

    def new_sampling_generator(self, seed_offset: int = 0) -> torch.Generator:
        """Create a device-matched generator for reproducible prior draws."""

        generator = torch.Generator(device=self.device)
        generator.manual_seed(self.config.seed + int(seed_offset))
        return generator

    def channel_nodes(self, indices):
        nodes = {index: spec.name for spec in self.node_specs for index in spec.channel_indices}
        return tuple(nodes[index] for index in indices)

    @torch.no_grad()
    def encode_observed_sequence(
        self,
        x: torch.Tensor,
        regime: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Convert chronological raw windows into posterior-mean causal states.

        ``x`` has shape ``[K,C,T]`` and represents one chronological file
        segment, not K independent batch items.  The node-local encoder first
        produces ``mu_epsilon`` for all windows.  The SCM then processes those
        means as one trajectory, optionally continuing from ``initial_state``.
        """

        if x.ndim != 3:
            raise ValueError("x must have shape [windows, channels, samples]")
        x = x.to(self.device, non_blocking=True)
        assert_finite(x, "input", self.channel_nodes(range(x.shape[1])))
        posterior = self.encoder(x.unsqueeze(0))
        mu_epsilon = posterior["mu_epsilon"]
        assert_finite(mu_epsilon[0], "posterior_epsilon_mean",
                      tuple(spec.name for spec in self.node_specs if spec.is_observed))

        regime_sequence = None
        if self.config.scm_condition_on_regime:
            if regime is None:
                raise ValueError("Regime-conditioned checkpoint requires regime ids")
            regime_sequence = regime.to(self.device, dtype=torch.long).unsqueeze(0)

        if initial_state is not None:
            initial_state = initial_state.to(self.device)
            if initial_state.shape != (1, len(self.node_specs), self.config.latent_dim):
                raise ValueError("initial_state must have shape [1,nodes,latent_dim]")

        causal = self.affine_scm_flow.forward_from_epsilon(
            mu_epsilon,
            regime=regime_sequence,
            initial_state=initial_state,
        )
        assert_finite(causal["z"][0], "posterior_z", self.affine_scm_flow.node_names)
        return causal["z"][0]

    @torch.no_grad()
    def sample_encoded_transitions(
        self,
        x_current: torch.Tensor,
        current_z_observed: torch.Tensor,
        previous_z_observed: torch.Tensor,
        current_regime: torch.Tensor | None,
        num_samples: int,
        interval_levels: tuple[float, ...],
        generator: torch.Generator,
        current_center_sec: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample full target windows for a batch of observed transitions.

        Shapes use ``B`` batches, ``N`` nodes, latent size ``D``, target count
        ``Y``, window length ``T``, and Monte Carlo sample count ``S``:

            x_current:            [B,C,T]
            current_z_observed:   [B,N,D]
            previous_z_observed:  [B,N,D]
            sampled target output:[S,B,Y,T]

        ``current_z_observed`` supplies current parent latents. The current
        target entry is present in that factual causal state, but
        ``sample_masked_target_window`` overwrites it and never includes it in
        the target prior context. ``previous_z_observed`` supplies history.
        """

        if x_current.ndim != 3:
            raise ValueError("x_current must have shape [batch, channels, samples]")
        if current_z_observed.shape != previous_z_observed.shape:
            raise ValueError("current and previous z tensors must have the same shape")
        if current_z_observed.ndim != 3:
            raise ValueError(
                "observed z tensors must have shape [batch, nodes, latent_dim]"
            )

        x_current = x_current.to(self.device, non_blocking=True)
        current_z_observed = current_z_observed.to(self.device)
        previous_z_observed = previous_z_observed.to(self.device)
        assert_finite(current_z_observed, "current_posterior_z", self.affine_scm_flow.node_names)
        assert_finite(previous_z_observed, "previous_posterior_z", self.affine_scm_flow.node_names)

        # Build a temporary two-window sequence to evaluate the same temporal
        # prior transition trained for k>0:
        #
        #   position 0 = previous observed state
        #   position 1 = current observed parent context
        #
        # Only position 1 is sampled and decoded. No 16-window chunk is formed.
        z_pair = torch.stack(
            (previous_z_observed, current_z_observed),
            dim=1,
        )
        regime_pair = None
        if self.config.scm_condition_on_regime:
            if current_regime is None:
                raise ValueError("Regime-conditioned checkpoint requires regime ids")
            current_regime = current_regime.to(self.device, dtype=torch.long)
            # The temporary previous position needs a valid shape, but sampling
            # window_index=1 reads the current position's regime. Duplicating the
            # current id avoids inventing unavailable previous-regime state.
            regime_pair = torch.stack((current_regime, current_regime), dim=1)

        center_sec_pair = None
        if self.temporal_prior.condition_on_elapsed_time:
            batch_size = current_z_observed.shape[0]
            if (
                current_center_sec is None
                or current_center_sec.shape != (batch_size,)
            ):
                raise ValueError(
                    "Elapsed-time-conditioned prior requires current_center_sec "
                    "with shape [batch]"
                )
            current_center_sec = current_center_sec.to(
                self.device,
                dtype=current_z_observed.dtype,
            )
            # Only window_index=1 is sampled, so the placeholder at position 0
            # is never read by the prior.
            center_sec_pair = torch.stack(
                (current_center_sec, current_center_sec),
                dim=1,
            )

        # The prior computes every target independently from the same factual
        # parents/history, even when several targets are sampled in one call.
        sampled = self.temporal_prior.sample_masked_target_window(
            z_observed=z_pair,
            target_node_names=self.target_node_names,
            num_samples=num_samples,
            regime=regime_pair,
            window_index=1,
            generator=generator,
            center_sec=center_sec_pair,
        )
        z_window = sampled["z_window"]
        observed_nodes = tuple(spec.name for spec in self.node_specs if spec.is_observed)
        assert_finite(sampled["mean"].movedim(0, 2), "prior_mean", observed_nodes)
        assert_finite(sampled["logvar"].movedim(0, 2), "prior_logvar", observed_nodes)
        assert_finite(z_window.movedim(0, 2), "prior_samples", self.affine_scm_flow.node_names)
        sample_count, batch_size, num_nodes, latent_dim = z_window.shape
        decoded = self.decoder(
            z_window.reshape(sample_count * batch_size, 1, num_nodes, latent_dim)
        )["x_recon"].reshape(
            sample_count,
            batch_size,
            len(self.channels),
            self.train_dataset.window_samples,
        )
        target_index = torch.as_tensor(
            self.target_channel_indices,
            device=self.device,
            dtype=torch.long,
        )
        reconstructed = decoded.index_select(dim=2, index=target_index)
        observed = x_current.index_select(dim=1, index=target_index)
        target_nodes = self.channel_nodes(self.target_channel_indices)
        assert_finite(reconstructed.movedim(0, 2), "decoded_normalized", target_nodes)

        # Convert both draws and observations to physical channel units before
        # CRPS. Thresholds are therefore in each sensor's physical units rather
        # than normalized training units.
        target_mean = torch.as_tensor(
            self.train_dataset.mean[list(self.target_channel_indices)],
            device=self.device,
            dtype=x_current.dtype,
        ).view(1, 1, -1, 1)
        target_std = torch.as_tensor(
            self.train_dataset.std[list(self.target_channel_indices)],
            device=self.device,
            dtype=x_current.dtype,
        ).view(1, 1, -1, 1)
        if self.config.normalize:
            reconstructed = reconstructed * target_std + target_mean
            observed = observed * target_std[0] + target_mean[0]
        assert_finite(reconstructed.movedim(0, 2), "decoded_physical", target_nodes)
        assert_finite(observed, "observed_physical", target_nodes)

        # sample_crps preserves [B,Y,T]. Quantiles below are also taken only over
        # S, leaving every physical sample independently addressable.
        crps, normalized_crps = scale_normalized_crps(
            reconstructed,
            observed,
            scale_floor=(
                target_std[0].abs().clamp_min(torch.finfo(x_current.dtype).eps)
                * PREDICTIVE_SCALE_FLOOR_FRACTION
            ),
        )
        assert_finite(crps, "crps", target_nodes)
        assert_finite(normalized_crps, "normalized_crps", target_nodes)
        intervals = []
        for level in interval_levels:
            lower_q = (1.0 - level) / 2.0
            upper_q = 1.0 - lower_q
            intervals.append(
                torch.stack(
                    (
                        torch.quantile(reconstructed, lower_q, dim=0),
                        torch.quantile(reconstructed, upper_q, dim=0),
                    ),
                    dim=0,
                )
            )

        median = torch.quantile(reconstructed, 0.5, dim=0)
        intervals = torch.stack(intervals, dim=0)
        assert_finite(median, "predictive_median", target_nodes)
        assert_finite(intervals.permute(2, 3, 0, 1, 4), "predictive_intervals", target_nodes)
        return {
            # [B,target_channels,T]
            "observed": observed.cpu(),
            "median": median.cpu(),
            "crps": crps.cpu(),
            "normalized_crps": normalized_crps.cpu(),
            # [levels,lower/upper,B,target_channels,T]
            "intervals": intervals.cpu(),
        }

    @torch.no_grad()
    def gated_encoded_transition(
        self,
        x_current: torch.Tensor,
        previous_z_selected: torch.Tensor,
        current_regime: torch.Tensor | None,
        current_center_sec: torch.Tensor | None,
        window_gate_thresholds: dict[str, float],
        tail_samples: int,
        num_samples: int,
        interval_levels: tuple[float, ...],
        generator: torch.Generator,
        return_diagnostics: bool = True,
    ) -> dict[
        str,
        torch.Tensor | dict[str, bool] | dict[str, float],
    ]:
        """Select one causal state per node in topological order.

        Both candidates for a masked observed node see the same selected parents
        and the same selected previous state. A bad median new-tail score
        rejects the measurement-conditioned F_psi candidate and routes the
        p_lambda mean to children and to the next window. Deterministic latent
        nodes are recomputed between their parents and children in graph order.

        Set ``return_diagnostics=False`` when only the selected state and gate
        flags are needed. The predictive draws and CRPS gate score are unchanged,
        while reconstruction summaries and predictive intervals are skipped.
        """

        if x_current.ndim != 3 or x_current.shape[0] != 1:
            raise ValueError("gated x_current must have shape [1,channels,samples]")
        expected_state = (1, len(self.node_specs), self.config.latent_dim)
        if previous_z_selected.shape != expected_state:
            raise ValueError(
                f"previous_z_selected must have shape {expected_state}"
            )
        if tail_samples < 1 or tail_samples > self.train_dataset.window_samples:
            raise ValueError("tail_samples must be within the reconstruction window")
        missing_thresholds = [
            name
            for name in self.target_channel_names
            if name not in window_gate_thresholds
        ]
        if missing_thresholds:
            raise ValueError(
                f"Missing window gate thresholds for {missing_thresholds}"
            )
        for name in self.target_channel_names:
            value = float(window_gate_thresholds[name])
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(
                    f"Invalid window gate threshold for {name!r}: {value}"
                )

        x_current = x_current.to(self.device, non_blocking=True)
        previous_z_selected = previous_z_selected.to(self.device)
        assert_finite(x_current, "input", self.channel_nodes(range(x_current.shape[1])))
        assert_finite(previous_z_selected, "previous_selected_z", self.affine_scm_flow.node_names)
        posterior = self.encoder(x_current.unsqueeze(1))
        mu_epsilon = posterior["mu_epsilon"][:, 0]
        assert_finite(mu_epsilon, "posterior_epsilon_mean",
                      tuple(spec.name for spec in self.node_specs if spec.is_observed))
        selected_z = torch.zeros_like(previous_z_selected)

        regime = None
        if self.config.scm_condition_on_regime:
            if current_regime is None or current_regime.shape != (1,):
                raise ValueError("Regime-conditioned checkpoint requires regime [1]")
            regime = current_regime.to(self.device, dtype=torch.long)

        center_sec = None
        if self.temporal_prior.condition_on_elapsed_time:
            if current_center_sec is None or current_center_sec.shape != (1,):
                raise ValueError("Elapsed-time-conditioned prior requires center_sec [1]")
            center_sec = current_center_sec.to(
                self.device,
                dtype=previous_z_selected.dtype,
            )

        spec_by_name = getattr(self, "_gating_spec_by_name", None)
        if spec_by_name is None:
            spec_by_name = {spec.name: spec for spec in self.node_specs}
            self._gating_spec_by_name = spec_by_name
        target_set = getattr(self, "_gating_target_set", None)
        if target_set is None:
            target_set = set(self.target_node_names)
            self._gating_target_set = target_set
        reconstructed_by_node: dict[str, torch.Tensor] = {}
        observed_by_node: dict[str, torch.Tensor] = {}
        crps_by_node: dict[str, torch.Tensor] = {}
        intervals_by_node: dict[str, torch.Tensor] = {}
        gated_node_flags: dict[str, bool] = {}
        window_gate_scores: dict[str, float] = {}
        gate_flag_names: list[str] = []
        gate_flag_tensors: list[torch.Tensor] = []

        tensor_cache = getattr(self, "_gating_tensor_cache", None)
        if tensor_cache is None:
            tensor_cache = {}
            self._gating_tensor_cache = tensor_cache

        for node_index, node_name in enumerate(self.affine_scm_flow.node_names):
            previous_i = previous_z_selected[:, node_index, :]
            spec = spec_by_name[node_name]
            if not spec.is_observed:
                selected_z[:, node_index, :] = (
                    self.affine_scm_flow.transition_deterministic_node(
                        node_name=node_name,
                        current_states=selected_z,
                        previous_state=previous_i,
                        regime=regime,
                    )["z"]
                )
                assert_finite(selected_z[:, node_index:node_index + 1], "deterministic_z", (node_name,))
                continue

            observed_index = self.affine_scm_flow.observed_node_index[node_name]
            factual = self.affine_scm_flow.transition_node(
                node_name=node_name,
                epsilon=mu_epsilon[:, observed_index, :],
                current_states=selected_z,
                previous_state=previous_i,
                regime=regime,
            )["z"]
            assert_finite(factual.unsqueeze(1), "posterior_z", (node_name,))

            if node_name not in target_set:
                selected_z[:, node_index, :] = factual
                continue

            prior = self.temporal_prior.transition_node(
                node_name=node_name,
                current_states=selected_z,
                previous_state=previous_i,
                regime=regime,
                center_sec=center_sec,
            )
            prior_mean = prior["mean"]
            prior_logvar = prior["logvar"]
            assert_finite(prior_mean.unsqueeze(1), "prior_mean", (node_name,))
            assert_finite(prior_logvar.unsqueeze(1), "prior_logvar", (node_name,))
            noise = torch.randn(
                (num_samples,) + tuple(prior_mean.shape),
                device=prior_mean.device,
                dtype=prior_mean.dtype,
                generator=generator,
            )
            sampled_z = prior_mean.unsqueeze(0) + torch.exp(
                0.5 * prior_logvar
            ).unsqueeze(0) * noise
            assert_finite(sampled_z.transpose(0, 1).unsqueeze(1), "prior_samples", (node_name,))

            decoded = self.decoder.decode_node(
                node_name,
                sampled_z.reshape(num_samples, 1, self.config.latent_dim),
            )[:, 0].reshape(
                num_samples,
                1,
                len(spec.channel_indices),
                self.train_dataset.window_samples,
            )
            channel_nodes = (node_name,) * len(spec.channel_indices)
            assert_finite(decoded.movedim(0, 2), "decoded_normalized", channel_nodes)
            tensor_key = (node_name, x_current.dtype)
            node_tensors = tensor_cache.get(tensor_key)
            if node_tensors is None:
                channel_index = torch.as_tensor(
                    spec.channel_indices,
                    device=self.device,
                    dtype=torch.long,
                )
                channel_mean = torch.as_tensor(
                    self.train_dataset.mean[list(spec.channel_indices)],
                    device=self.device,
                    dtype=x_current.dtype,
                ).view(1, 1, -1, 1)
                channel_std = torch.as_tensor(
                    self.train_dataset.std[list(spec.channel_indices)],
                    device=self.device,
                    dtype=x_current.dtype,
                ).view(1, 1, -1, 1)
                scale_floor = (
                    channel_std[0]
                    .abs()
                    .clamp_min(torch.finfo(x_current.dtype).eps)
                    * PREDICTIVE_SCALE_FLOOR_FRACTION
                )
                if not bool(torch.isfinite(scale_floor).all()) or bool(
                    (scale_floor <= 0).any()
                ):
                    raise ValueError(
                        "Predictive scale floor must be finite and positive"
                    )
                node_tensors = (
                    channel_index,
                    channel_mean,
                    channel_std,
                    scale_floor,
                )
                tensor_cache[tensor_key] = node_tensors
            channel_index, channel_mean, channel_std, scale_floor = node_tensors
            observed = x_current.index_select(dim=1, index=channel_index)
            if self.config.normalize:
                decoded = decoded * channel_std + channel_mean
                observed = observed * channel_std[0] + channel_mean[0]
            assert_finite(decoded.movedim(0, 2), "decoded_physical", channel_nodes)
            assert_finite(observed, "observed_physical", channel_nodes)

            crps, normalized_crps = scale_normalized_crps(
                decoded,
                observed,
                scale_floor=scale_floor,
                validate_scale_floor=False,
            )
            # Reject NaN/Inf before a NaN comparison can accept a measurement.
            assert_finite(crps, "crps", channel_nodes)
            assert_finite(normalized_crps, "normalized_crps", channel_nodes)
            threshold_values = tuple(
                float(window_gate_thresholds[name]) for name in spec.channels
            )
            threshold_key = (node_name, crps.dtype, threshold_values)
            threshold = tensor_cache.get(threshold_key)
            if threshold is None:
                threshold = torch.as_tensor(
                    threshold_values,
                    device=crps.device,
                    dtype=crps.dtype,
                ).view(1, -1, 1)
                tensor_cache[threshold_key] = threshold
            gate_score = new_tail_median_score(normalized_crps, tail_samples)
            assert_finite(gate_score, "gate_score", channel_nodes)
            flagged_tensor = (gate_score >= threshold[..., 0]).any()
            if return_diagnostics:
                flagged = bool(flagged_tensor.item())
                selected_z[:, node_index, :] = prior_mean if flagged else factual
                gated_node_flags[node_name] = flagged
                window_gate_scores.update(
                    {
                        name: float(gate_score[0, channel_index].item())
                        for channel_index, name in enumerate(spec.channels)
                    }
                )

                intervals = []
                for level in interval_levels:
                    lower_q = (1.0 - level) / 2.0
                    intervals.append(
                        torch.stack(
                            (
                                torch.quantile(decoded, lower_q, dim=0),
                                torch.quantile(decoded, 1.0 - lower_q, dim=0),
                            ),
                            dim=0,
                        )
                    )
                reconstructed_by_node[node_name] = torch.quantile(
                    decoded, 0.5, dim=0
                )
                observed_by_node[node_name] = observed
                crps_by_node[node_name] = crps
                intervals_by_node[node_name] = torch.stack(intervals, dim=0)
                assert_finite(reconstructed_by_node[node_name], "predictive_median", channel_nodes)
                assert_finite(intervals_by_node[node_name].permute(2, 3, 0, 1, 4),
                              "predictive_intervals", channel_nodes)
            else:
                selected_z[:, node_index, :] = torch.where(
                    flagged_tensor,
                    prior_mean,
                    factual,
                )
                gate_flag_names.append(node_name)
                gate_flag_tensors.append(flagged_tensor)

        if not return_diagnostics:
            flag_values = torch.stack(gate_flag_tensors).cpu().tolist()
            return {
                "selected_z": selected_z,
                "gated_node_flags": dict(
                    zip(gate_flag_names, map(bool, flag_values), strict=True)
                ),
            }

        # Preserve configured target/channel order in the existing JSON schema.
        return {
            "selected_z": selected_z,
            "observed": torch.cat(
                [observed_by_node[name] for name in self.target_node_names], dim=1
            ).cpu(),
            "median": torch.cat(
                [reconstructed_by_node[name] for name in self.target_node_names],
                dim=1,
            ).cpu(),
            "crps": torch.cat(
                [crps_by_node[name] for name in self.target_node_names], dim=1
            ).cpu(),
            "intervals": torch.cat(
                [intervals_by_node[name] for name in self.target_node_names],
                dim=3,
            ).cpu(),
            "gated_node_flags": gated_node_flags,
            "window_gate_scores": window_gate_scores,
        }

    @torch.no_grad()
    def initialize_streaming_step(
        self,
        dataset: WRStreamingWindowDataset,
    ) -> dict:
        """Encode the first window and return state without masked prediction.

        A transition mechanism needs a previous target state. Window zero has no
        predecessor, so it initializes ``previous_z_selected`` for the caller and
        contributes no CRPS or anomaly decision. The raw target is returned only
        to retain observed history during initialization.
        """

        item = dataset[0]
        x = item["x"]
        regime = item["regime"]
        if not isinstance(x, torch.Tensor) or not isinstance(regime, torch.Tensor):
            raise TypeError("Streaming dataset returned invalid x tensor")
        with numerical_context(dataset.file_path, 0):
            current_z = self.encode_observed_sequence(
                x.unsqueeze(0),
                regime=regime.unsqueeze(0),
            )

        sample_indices = item["sample_indices"]
        time_sec = item["time_sec"]
        if not isinstance(sample_indices, torch.Tensor) or not isinstance(
            time_sec,
            torch.Tensor,
        ):
            raise TypeError("Streaming dataset returned invalid time metadata")

        # Return the observed target in physical units directly from raw_x. The
        # evaluation can retain initialization history, but no masked CRPS exists
        # until the second window supplies a transition.
        raw_target = dataset.raw_x[
            sample_indices.numpy()[:, None],
            np.asarray(self.target_channel_indices)[None, :],
        ]
        return {
            "selected_z": current_z,
            "step_index": 0,
            "total_steps": len(dataset),
            "done": len(dataset) == 1,
            "initialized": True,
            "sample_indices": sample_indices.tolist(),
            "time_sec": time_sec.tolist(),
            "observed": raw_target.tolist(),
        }

    @torch.no_grad()
    def predict_streaming_step(
        self,
        dataset: WRStreamingWindowDataset,
        step_index: int,
        previous_z_selected: torch.Tensor,
        window_gate_thresholds: dict[str, float],
        num_samples: int,
        interval_levels: Iterable[float],
        generator: torch.Generator,
        return_diagnostics: bool = True,
    ) -> dict:
        """Run exactly one transition and return one full reconstructed window.

        This function processes one window, without iterating over future
        windows. The caller carries ``previous_z_selected`` between calls and
        uses the returned ``selected_z`` for the next transition.

        Result arrays are transposed to ``[T,target_channels]`` so row ``j``
        maps directly to ``sample_indices[j]``.

        ``return_diagnostics=False`` returns only the selected state and gate
        flags for metric-only rollouts.
        """

        self.validate_sampling_options(
            num_samples=num_samples,
            streaming_stride_samples=dataset.streaming_stride_samples,
            batch_size=1,
        )
        if dataset.streaming_stride_samples != self.transition_stride_samples:
            raise ValueError(
                "Streaming dataset stride must match the checkpoint training stride"
            )
        levels = (
            validate_interval_levels(interval_levels) if return_diagnostics else ()
        )
        if step_index < 1 or step_index >= len(dataset):
            raise IndexError(
                f"step_index={step_index} is outside [1, {len(dataset) - 1}]"
            )

        item = dataset[step_index]
        x = item["x"]
        regime = item["regime"]
        center_sec = item["center_sec"]
        if not all(
            isinstance(value, torch.Tensor)
            for value in (x, regime, center_sec)
        ):
            raise TypeError("Streaming dataset returned invalid model inputs")

        # One live request is one batch element. Node candidates are constructed,
        # scored, and selected immediately so a rejected parent measurement is
        # not routed into its children.
        x_batch = x.unsqueeze(0).to(self.device)
        with numerical_context(dataset.file_path, step_index):
            result = self.gated_encoded_transition(
                x_current=x_batch,
                previous_z_selected=previous_z_selected,
                current_regime=regime.unsqueeze(0),
                current_center_sec=center_sec.unsqueeze(0),
                window_gate_thresholds=window_gate_thresholds,
                tail_samples=dataset.streaming_stride_samples,
                num_samples=num_samples,
                interval_levels=levels,
                generator=generator,
                return_diagnostics=return_diagnostics,
            )

        if not return_diagnostics:
            return result

        interval_payload = {}
        for level_index, level in enumerate(levels):
            label = str(int(round(level * 100)))
            # [target,T] -> [T,target] matches one row per physical sample in JSON.
            interval_payload[label] = {
                "lower": result["intervals"][level_index, 0, 0]
                .transpose(0, 1)
                .tolist(),
                "upper": result["intervals"][level_index, 1, 0]
                .transpose(0, 1)
                .tolist(),
            }

        sample_indices = item["sample_indices"]
        time_sec = item["time_sec"]
        if not isinstance(sample_indices, torch.Tensor) or not isinstance(
            time_sec,
            torch.Tensor,
        ):
            raise TypeError("Streaming dataset returned invalid time metadata")

        return {
            "selected_z": result["selected_z"],
            "step_index": int(step_index),
            "total_steps": len(dataset),
            "done": step_index + 1 >= len(dataset),
            "initialized": False,
            "sample_indices": sample_indices.tolist(),
            "time_sec": time_sec.tolist(),
            "observed": result["observed"][0].transpose(0, 1).tolist(),
            "median": result["median"][0].transpose(0, 1).tolist(),
            "intervals": interval_payload,
            "crps": result["crps"][0].transpose(0, 1).tolist(),
            "gated_node_flags": result["gated_node_flags"],
            "window_gate_scores": result["window_gate_scores"],
            # If T=32 and stride=4, offsets 0..27 are overlapping history and
            # offsets 28..31 are the four newly arrived samples. Evaluation
            # uses this boundary for one-score-per-physical-sample logic.
            "new_tail_start_offset": (
                self.train_dataset.window_samples - dataset.streaming_stride_samples
            ),
        }

    @torch.no_grad()
    def calibrate_validation_thresholds(
        self,
        percentile: float | Iterable[float] = 95.0,
        num_samples: int = 100,
        batch_size: int = 64,
        interval_levels: Iterable[float] = DEFAULT_INTERVAL_LEVELS,
    ) -> dict:
        """Calibrate gate scores and point diagnostics from validation.

        Windows are encoded in batches for speed, but transition pairs remain
        chronological and state is reset only at file boundaries. The stored
        state is constructed from observed posterior-mean noise, and each masked
        node independently receives observed parents/history. Pointwise raw CRPS
        thresholds are retained as diagnostics. State selection and window-level
        alert persistence use the median normalized-CRPS score per new tail.
        """

        scalar_percentile = isinstance(percentile, int | float)
        percentiles = (
            (float(percentile),)
            if scalar_percentile
            else tuple(float(value) for value in percentile)
        )
        if not percentiles:
            raise ValueError("At least one percentile is required")
        if len(set(percentiles)) != len(percentiles):
            raise ValueError("percentiles must be unique")
        if any(value < 0.0 or value > 100.0 for value in percentiles):
            raise ValueError("percentile must be between 0 and 100")
        streaming_stride_samples = int(self.transition_stride_samples)
        self.validate_sampling_options(
            num_samples=num_samples,
            streaming_stride_samples=streaming_stride_samples,
            batch_size=batch_size,
        )
        levels = validate_interval_levels(interval_levels)
        validation_files = sorted((self.config.data_dir / "val").glob("*.txt"))
        if not validation_files:
            raise FileNotFoundError(
                f"No validation files found in {self.config.data_dir / 'val'}"
            )

        # One generator is advanced through files in deterministic sorted order.
        # Repeating calibration with the same seed/config reproduces all prior
        # draws and therefore the percentile thresholds.
        generator = self.new_sampling_generator(seed_offset=0)
        point_scores_by_target: list[list[np.ndarray]] = [
            [] for _ in self.target_channel_names
        ]
        window_scores_by_target: list[list[np.ndarray]] = [
            [] for _ in self.target_channel_names
        ]
        windows_by_file: dict[str, int] = {}
        scored_samples_by_file: dict[str, int] = {}

        for file_path in validation_files:
            dataset = self.make_streaming_dataset(
                file_path,
                streaming_stride_samples,
            )
            # Batching is only a compute optimization. shuffle=False and the
            # pairing logic below preserve exact chronological transitions.
            loader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=0,
            )
            windows_by_file[file_path.name] = len(dataset)
            scored_samples_by_file[file_path.name] = (
                len(dataset) - 1
            ) * streaming_stride_samples

            previous_batch_last_z: torch.Tensor | None = None
            for batch_index, batch in enumerate(loader):
                x = batch["x"].to(self.device, non_blocking=True)
                regime = batch["regime"]
                center_sec = batch["center_sec"]
                window_offset = batch_index * batch_size
                with numerical_context(file_path, window_offset):
                    current_z_all = self.encode_observed_sequence(
                        x,
                        regime=regime,
                        initial_state=previous_batch_last_z,
                    )

                if previous_batch_last_z is None:
                    # The first row initializes file state and has no transition.
                    if x.shape[0] == 1:
                        previous_batch_last_z = current_z_all[-1:].detach()
                        continue
                    x_transition = x[1:]
                    current_z = current_z_all[1:]
                    previous_z = current_z_all[:-1]
                    current_regime = regime[1:]
                    current_center_sec = center_sec[1:]
                else:
                    # Pair the first row with the final observed latent from the
                    # preceding batch; remaining rows pair with their immediate
                    # predecessor inside this batch. No generated state is used.
                    x_transition = x
                    current_z = current_z_all
                    previous_z = torch.cat(
                        (previous_batch_last_z, current_z_all[:-1]),
                        dim=0,
                    )
                    current_regime = regime
                    current_center_sec = center_sec

                with numerical_context(file_path, window_offset + int(previous_batch_last_z is None)):
                    result = self.sample_encoded_transitions(
                        x_current=x_transition,
                        current_z_observed=current_z,
                        previous_z_observed=previous_z,
                        current_regime=current_regime,
                        num_samples=num_samples,
                        interval_levels=levels,
                        generator=generator,
                        current_center_sec=current_center_sec,
                    )
                # Score only samples that arrived since the preceding rolling
                # window. Overlapping history is reconstructed but not counted
                # again in the validation threshold distribution.
                # Raw point scores are retained as diagnostics. The state gate
                # gets one dimensionless, robust score per transition window.
                tail_crps = new_tail_crps(
                    result["crps"],
                    streaming_stride_samples,
                ).numpy()
                window_scores = new_tail_median_score(
                    result["normalized_crps"],
                    streaming_stride_samples,
                ).numpy()
                for channel_index in range(len(self.target_channel_names)):
                    point_scores_by_target[channel_index].append(
                        tail_crps[:, channel_index, :].reshape(-1)
                    )
                    window_scores_by_target[channel_index].append(
                        window_scores[:, channel_index].reshape(-1)
                    )
                previous_batch_last_z = current_z_all[-1:].detach()

        # Test data never enters either calibration distribution.
        point_score_counts = {}
        point_score_arrays = {}
        window_score_counts = {}
        window_score_arrays = {}
        for channel_index, channel_name in enumerate(self.target_channel_names):
            point_scores = np.concatenate(
                point_scores_by_target[channel_index], axis=0
            )
            window_scores = np.concatenate(
                window_scores_by_target[channel_index], axis=0
            )
            point_score_arrays[channel_name] = point_scores
            window_score_arrays[channel_name] = window_scores
            point_score_counts[channel_name] = int(point_scores.size)
            window_score_counts[channel_name] = int(window_scores.size)

        common = {
            "evaluation_mode": CALIBRATION_MODE,
            "state_source": "previous_observed_causal_state",
            "target_context": CALIBRATION_CONTEXT,
            "calibration_statistic": CALIBRATION_STATISTIC,
            "alert_calibration_statistic": ALERT_CALIBRATION_STATISTIC,
            "crps_normalization": CRPS_NORMALIZATION,
            "predictive_scale_floor_fraction": (
                PREDICTIVE_SCALE_FLOOR_FRACTION
            ),
            "live_gate_rule": LIVE_GATE_RULE,
            "score_new_tail_only": True,
            "checkpoint": (
                str(self.checkpoint_path.resolve())
                if self.checkpoint_path is not None
                else "in_memory_experiment"
            ),
            "checkpoint_size": (
                self.checkpoint_path.stat().st_size
                if self.checkpoint_path is not None
                else None
            ),
            "checkpoint_mtime_ns": (
                self.checkpoint_path.stat().st_mtime_ns
                if self.checkpoint_path is not None
                else None
            ),
            "config": str(self.config_path.resolve()),
            "training_config": config_to_jsonable(self.config),
            "contemporaneous": getattr(self.config, "contemporaneous", True),
            "score_counts": point_score_counts,
            "window_gate_score_counts": window_score_counts,
            "validation_windows_by_file": windows_by_file,
            "validation_scored_samples_by_file": scored_samples_by_file,
            "targets": list(self.target_channel_names),
            "num_samples": int(num_samples),
            "streaming_stride_samples": int(streaming_stride_samples),
            "streaming_stride_seconds": (
                streaming_stride_samples / self.config.sample_rate_hz
            ),
            "sample_rate_hz": self.config.sample_rate_hz,
            "window_samples": self.train_dataset.window_samples,
            "interval_levels": [int(round(level * 100)) for level in levels],
            "seed": self.config.seed,
        }
        calibrations = {}
        for value in percentiles:
            calibrations[f"{value:g}"] = {
                **common,
                "percentile": value,
                "thresholds": {
                    name: float(np.percentile(scores, value))
                    for name, scores in point_score_arrays.items()
                },
                "window_gate_thresholds": {
                    name: float(np.percentile(scores, value))
                    for name, scores in window_score_arrays.items()
                },
            }
        if scalar_percentile:
            return calibrations[f"{percentiles[0]:g}"]
        return calibrations

    def validate_calibration(
        self,
        calibration: dict,
        num_samples: int,
        percentile: float | None = None,
    ) -> None:
        """Reject thresholds produced by a different streaming score process.

        CRPS percentiles are meaningful only for the score population that
        produced them. Checkpoint, config, target order, sample count, window
        length, sample rate, stride, percentile, and state/scoring semantics are
        therefore treated as part of the calibration's identity.
        """

        expected = {
            "evaluation_mode": CALIBRATION_MODE,
            "contemporaneous": getattr(self.config, "contemporaneous", True),
            "state_source": "previous_observed_causal_state",
            "target_context": CALIBRATION_CONTEXT,
            "calibration_statistic": CALIBRATION_STATISTIC,
            "alert_calibration_statistic": ALERT_CALIBRATION_STATISTIC,
            "crps_normalization": CRPS_NORMALIZATION,
            "predictive_scale_floor_fraction": (
                PREDICTIVE_SCALE_FLOOR_FRACTION
            ),
            "live_gate_rule": LIVE_GATE_RULE,
            "score_new_tail_only": True,
            "num_samples": int(num_samples),
            "streaming_stride_samples": int(self.transition_stride_samples),
            "sample_rate_hz": self.config.sample_rate_hz,
            "window_samples": self.train_dataset.window_samples,
            "checkpoint": (
                str(self.checkpoint_path.resolve())
                if self.checkpoint_path is not None
                else "in_memory_experiment"
            ),
            "checkpoint_size": (
                self.checkpoint_path.stat().st_size
                if self.checkpoint_path is not None
                else None
            ),
            "checkpoint_mtime_ns": (
                self.checkpoint_path.stat().st_mtime_ns
                if self.checkpoint_path is not None
                else None
            ),
            "config": str(self.config_path.resolve()),
            "training_config": config_to_jsonable(self.config),
        }
        if percentile is not None:
            expected["percentile"] = float(percentile)
        mismatches = {
            key: (calibration.get(key), value)
            for key, value in expected.items()
            if calibration.get(key) != value
        }
        if calibration.get("targets") != list(self.target_channel_names):
            mismatches["targets"] = (
                calibration.get("targets"),
                list(self.target_channel_names),
            )
        if mismatches:
            details = ", ".join(
                f"{key}: file={actual!r}, requested={expected_value!r}"
                for key, (actual, expected_value) in mismatches.items()
            )
            raise ValueError(
                "CRPS threshold calibration is incompatible with this evaluation: "
                + details
            )

    @staticmethod
    def validate_sampling_options(
        num_samples: int,
        streaming_stride_samples: int,
        batch_size: int,
    ) -> None:
        if num_samples < 2:
            raise ValueError("num_samples must be >= 2 for probabilistic CRPS")
        if streaming_stride_samples < 1:
            raise ValueError("streaming_stride_samples must be >= 1")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")


def validate_interval_levels(levels: Iterable[float]) -> tuple[float, ...]:
    """Validate and canonicalize central predictive interval levels."""

    result = tuple(float(level) for level in levels)
    if not result:
        raise ValueError("At least one interval level is required")
    if any(level <= 0.0 or level >= 1.0 for level in result):
        raise ValueError("Interval levels must be strictly between 0 and 1")
    if len(set(result)) != len(result):
        raise ValueError("Interval levels must be unique")
    return tuple(sorted(result))


def scale_normalized_crps(
    samples: torch.Tensor,
    observation: torch.Tensor,
    scale_floor: float | torch.Tensor,
    *,
    validate_scale_floor: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return physical CRPS and CRPS divided by predictive MC spread."""

    crps = sample_crps(samples, observation)
    floor = torch.as_tensor(
        scale_floor,
        device=samples.device,
        dtype=samples.dtype,
    )
    if validate_scale_floor and (
        not bool(torch.isfinite(floor).all()) or bool((floor <= 0).any())
    ):
        raise ValueError("scale_floor must contain finite positive values")
    predictive_scale = samples.std(dim=0, correction=0).clamp_min(floor)
    return crps, crps / predictive_scale


def new_tail_median_score(
    scores: torch.Tensor,
    tail_samples: int,
) -> torch.Tensor:
    """Return one per-channel median score over the newly arrived tail."""

    return torch.quantile(
        new_tail_crps(scores, tail_samples),
        0.5,
        dim=-1,
    )


def new_tail_crps(crps: torch.Tensor, tail_samples: int) -> torch.Tensor:
    """Return every newly arrived physical-sample CRPS value."""

    if crps.ndim < 1:
        raise ValueError("crps must have a time dimension")
    if tail_samples < 1 or tail_samples > crps.shape[-1]:
        raise ValueError("tail_samples must be within the CRPS time dimension")
    return crps[..., -tail_samples:]


def save_calibration(path: str | Path, calibration: dict) -> None:
    """Write one human-readable validation CRPS calibration file."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(calibration, handle, indent=2)
        handle.write("\n")


def load_calibration(path: str | Path) -> dict:
    """Load one validation-derived CRPS calibration file."""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"CRPS threshold file does not exist: {path}. Run validation calibration first."
        )
    with path.open("r", encoding="utf-8") as handle:
        calibration = json.load(handle)
    if not isinstance(calibration.get("thresholds"), dict):
        raise ValueError(f"Calibration file {path} has no threshold mapping")
    if not isinstance(calibration.get("window_gate_thresholds"), dict):
        raise ValueError(
            f"Calibration file {path} has no window gate threshold mapping"
        )
    return calibration
