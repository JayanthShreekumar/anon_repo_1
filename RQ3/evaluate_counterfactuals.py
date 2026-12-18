#!/usr/bin/env python3
"""Evaluate matched final-window throttle counterfactuals on EGT.

For each reviewed pair, the continued-regime chunk supplies the baseline
history and abducted innovations. The transition chunk supplies only the
alternative final throttle window. That window is encoded and mapped to a
throttle state under the baseline history, then clamped while the final graph
states are recomputed with the baseline innovations held fixed. The predicted
EGT effect is compared with a matched observed difference-in-differences.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/vae_scm_matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.wr_state_space_dataset import (
    REGIME_TO_ID,
    assign_regimes,
    window_regime_id,
)
from losses import sample_crps
from main import load_graph_config
from RQ3.counterfactual_core import (
    action_state_under_control_history,
    assert_counterfactual_invariants,
    descendants_of,
    rollout_final_intervention,
    sample_posterior,
)
from RQ3.prepare_pairs import (
    DEFAULT_OUTPUT_DIR as DEFAULT_PAIR_DIR,
    DEFAULT_RUN_DIR,
    EGT_CHANNEL,
    THROTTLE_CHANNEL,
    Geometry,
    RunData,
    extract_chunk,
    load_boundaries,
    load_runs,
    load_saved_setup,
)
from utils.masked_reconstruction_eval import MaskedReconstructionEvaluator
from utils.training import configure_wandb_local_dirs


DEFAULT_CHECKPOINT = "checkpoint_best_streaming_crps.pt"
WANDB_PROJECT = "rq3_wr_icm_flow_new_graph"
GROUND_TRUTH_COLOR = "#1f77b4"
REFERENCE_COLOR = "#6b7280"
INTERVENTION_COLOR = "#d62728"
EFFECT_COLOR = "#2ca02c"
PAPER_LINE_WIDTH = 2.8
TRUE_REVIEW_VALUES = frozenset({"1", "true", "yes", "y", "keep"})
FALSE_REVIEW_VALUES = frozenset({"0", "false", "no", "n", "reject", "x"})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--checkpoint", type=Path, default=Path(DEFAULT_CHECKPOINT))
    parser.add_argument(
        "--pairs-csv",
        type=Path,
        default=DEFAULT_PAIR_DIR / "transition_control_pairs.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--intervention-node", default="C")
    parser.add_argument("--outcome-node", default="Y")
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument(
        "--max-plots",
        type=int,
        default=0,
        help="Maximum plots to save/upload; 0 means every selected pair.",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--require-reviewed",
        action="store_true",
        help="Require at least one explicit keep/reject value in manual_keep.",
    )
    parser.add_argument(
        "--wandb-mode",
        choices=("online", "offline", "disabled"),
        default="online",
    )
    parser.add_argument("--wandb-project", default=WANDB_PROJECT)
    parser.add_argument("--wandb-entity", default="")
    parser.add_argument("--wandb-run-name", default="")
    parser.add_argument("--wandb-group", default="")
    parser.add_argument("--wandb-progress-every", type=int, default=10)
    return parser.parse_args(argv)


def stable_pair_seed(seed: int, pair_id: str) -> int:
    digest = hashlib.sha256(pair_id.encode("utf-8")).digest()
    offset = int.from_bytes(digest[:8], "little")
    return (int(seed) + offset) % (2**63 - 1)


def selected_pairs(path: Path, require_reviewed: bool) -> pd.DataFrame:
    pairs = pd.read_csv(path)
    required = {
        "event_id",
        "factual_run_id",
        "factual_final_start",
        "control_run_id",
        "control_final_start",
    }
    missing = sorted(required.difference(pairs.columns))
    if missing:
        raise ValueError(f"Pair CSV is missing required columns: {missing}")

    if "manual_keep" in pairs:
        values = pairs["manual_keep"].fillna("").astype(str).str.strip().str.lower()
        invalid = sorted(
            set(values).difference(TRUE_REVIEW_VALUES | FALSE_REVIEW_VALUES | {""})
        )
        if invalid:
            raise ValueError(f"Unrecognized manual_keep values: {invalid}")
        reviewed = values != ""
        if reviewed.any():
            pairs = pairs.loc[values.isin(TRUE_REVIEW_VALUES)].copy()
        elif require_reviewed:
            raise ValueError(
                "No pairs have been reviewed. Mark manual_keep as keep/reject first."
            )
    elif require_reviewed:
        raise ValueError("--require-reviewed needs a manual_keep column")

    if pairs.empty:
        raise ValueError("No pairs were selected for evaluation")
    return pairs.reset_index(drop=True)


def extract_regime_chunk(
    run: RunData,
    final_start: int,
    geometry: Geometry,
) -> np.ndarray:
    sample_regime = assign_regimes(run.elapsed_sec, run.boundary)
    first_start = final_start - (
        geometry.chunk_length - 1
    ) * geometry.stride_samples
    starts = first_start + np.arange(geometry.chunk_length) * geometry.stride_samples
    regimes = []
    for start in starts:
        start = int(start)
        center = start + geometry.window_samples // 2
        values = sample_regime[start : start + geometry.window_samples]
        regimes.append(window_regime_id(values, int(sample_regime[center])))
    return np.asarray(regimes, dtype=np.int64)


def observed_difference_in_differences(
    factual: np.ndarray,
    control: np.ndarray,
) -> np.ndarray:
    """Return the final-window outcome contrast relative to each prior window."""

    if factual.shape != control.shape or factual.ndim != 2 or factual.shape[0] < 2:
        raise ValueError("factual and control must share shape [K,T] with K >= 2")
    factual_change = factual[-1] - float(factual[-2].mean())
    control_change = control[-1] - float(control[-2].mean())
    return factual_change - control_change


def effect_crps_metrics(
    predicted_effect_samples: np.ndarray,
    observed_effect: np.ndarray,
) -> tuple[float, float]:
    """Return model and zero-effect CRPS averaged over the final window."""

    samples = torch.as_tensor(predicted_effect_samples)
    observation = torch.as_tensor(observed_effect, dtype=samples.dtype)
    model_crps = sample_crps(samples, observation)
    zero_crps = sample_crps(torch.zeros_like(samples), observation)
    return float(model_crps.mean()), float(zero_crps.mean())


class RQ3CounterfactualEvaluator:
    """Load one model and evaluate reviewed transition/baseline pairs."""

    def __init__(
        self,
        run_dir: Path,
        checkpoint: Path,
        split: str,
        device: str | None,
        intervention_node: str,
        outcome_node: str,
    ) -> None:
        self.run_dir = Path(run_dir)
        checkpoint = Path(checkpoint)
        self.checkpoint_path = (
            checkpoint if checkpoint.is_absolute() else self.run_dir / checkpoint
        )
        self.model = MaskedReconstructionEvaluator(
            self.checkpoint_path, device=device
        )
        self.device = self.model.device
        self.config = self.model.config
        self.saved, self.geometry, pair_channels = load_saved_setup(self.config)
        self.flow = self.model.affine_scm_flow
        self.encoder = self.model.encoder
        self.decoder = self.model.decoder
        self.channels = tuple(self.model.channels)
        if tuple(pair_channels) != self.channels:
            raise ValueError("Pair builder and loaded model use different channel orders")
        if self.geometry.chunk_length != self.config.chunk_length:
            raise ValueError("Pair geometry and model chunk length differ")
        if self.geometry.window_samples != self.model.train_dataset.window_samples:
            raise ValueError("Pair geometry and model window length differ")

        self.graph = load_graph_config(Path(self.saved["graph_path"]))
        self.intervention_node = intervention_node
        self.outcome_node = outcome_node
        self.spec_by_name = {spec.name: spec for spec in self.model.node_specs}
        for node_name in (intervention_node, outcome_node):
            if node_name not in self.spec_by_name:
                raise ValueError(f"Unknown graph node {node_name!r}")
            if not self.spec_by_name[node_name].is_observed:
                raise ValueError(f"Node {node_name!r} must have a sensor decoder")
        descendants = descendants_of(self.flow, intervention_node)
        if outcome_node not in descendants:
            raise ValueError(
                f"Outcome {outcome_node!r} is not a descendant of "
                f"intervention {intervention_node!r}"
            )

        boundaries = load_boundaries(Path(self.saved["boundaries_csv"]))
        runs = load_runs(
            Path(self.saved["data_dir"]),
            split,
            boundaries,
            self.geometry,
            list(self.channels),
        )
        self.run_by_id = {run.run_id: run for run in runs}

    def _normalized_chunk(self, raw_chunk: np.ndarray) -> torch.Tensor:
        # Pair extraction returns [K,T,C]; the model expects [1,K,C,T].
        values = np.transpose(raw_chunk, (0, 2, 1)).astype(np.float32)
        if self.config.normalize:
            values = (
                values - self.model.train_dataset.mean[None, :, None]
            ) / self.model.train_dataset.std[None, :, None]
        return torch.as_tensor(values, device=self.device).unsqueeze(0)

    def _physical_node(self, values: torch.Tensor, node_name: str) -> np.ndarray:
        result = values.detach().cpu().numpy()
        if not self.config.normalize:
            return result
        indices = np.asarray(self.spec_by_name[node_name].channel_indices)
        shape = (1,) * (result.ndim - 2) + (len(indices), 1)
        mean = self.model.train_dataset.mean[indices].reshape(shape)
        std = self.model.train_dataset.std[indices].reshape(shape)
        return result * std + mean

    @torch.no_grad()
    def evaluate_pair(
        self,
        pair: pd.Series,
        num_samples: int,
        seed: int,
    ) -> dict[str, object]:
        factual_run = self.run_by_id[str(pair["factual_run_id"])]
        control_run = self.run_by_id[str(pair["control_run_id"])]
        factual = extract_chunk(
            factual_run, int(pair["factual_final_start"]), self.geometry
        )
        control = extract_chunk(
            control_run, int(pair["control_final_start"]), self.geometry
        )
        control_x = self._normalized_chunk(control)

        action_x = control_x.clone()
        intervention_spec = self.spec_by_name[self.intervention_node]
        action_raw = np.transpose(factual[-1], (1, 0)).astype(np.float32)
        action_normalized = self._normalized_chunk(factual)[0, -1]
        channel_indices = list(intervention_spec.channel_indices)
        action_x[:, -1, channel_indices] = action_normalized[channel_indices]

        control_posterior = self.encoder(control_x)
        action_posterior = self.encoder(action_x)
        intervention_observed_index = self.flow.observed_node_index[
            self.intervention_node
        ]

        # The encoder is node-local: replacing throttle must not change any
        # other innovation posterior or any earlier throttle posterior.
        other_observed = [
            index
            for index in range(len(self.flow.observed_node_names))
            if index != intervention_observed_index
        ]
        torch.testing.assert_close(
            action_posterior["mu_epsilon"][:, :, other_observed],
            control_posterior["mu_epsilon"][:, :, other_observed],
            atol=0.0,
            rtol=0.0,
        )
        torch.testing.assert_close(
            action_posterior["mu_epsilon"][:, :-1, intervention_observed_index],
            control_posterior["mu_epsilon"][:, :-1, intervention_observed_index],
            atol=0.0,
            rtol=0.0,
        )

        regime = None
        final_regime = None
        if self.config.scm_condition_on_regime:
            regime_values = extract_regime_chunk(
                control_run, int(pair["control_final_start"]), self.geometry
            )
            regime = torch.as_tensor(
                regime_values, dtype=torch.long, device=self.device
            ).unsqueeze(0)

        # First construct the fixed action state from posterior means under the
        # baseline history. This is the latent representation of the requested
        # physical throttle window used in every posterior counterfactual draw.
        mean_z = self.flow.forward_from_epsilon(
            control_posterior["mu_epsilon"], regime=regime
        )["z"]
        action_epsilon = action_posterior["mu_epsilon"][
            :, -1, intervention_observed_index
        ]
        mean_final_regime = regime[:, -1] if regime is not None else None
        fixed_action_z = action_state_under_control_history(
            self.flow,
            node_name=self.intervention_node,
            action_epsilon=action_epsilon,
            baseline_z=mean_z,
            final_regime=mean_final_regime,
        )

        pair_id = str(pair["event_id"])
        generator = torch.Generator(device=self.device)
        generator.manual_seed(stable_pair_seed(seed, pair_id))
        epsilon, _ = sample_posterior(
            control_posterior["mu_epsilon"],
            control_posterior["logvar_epsilon"],
            num_samples,
            generator,
        )
        sample_regime = (
            regime.expand(num_samples, -1) if regime is not None else None
        )
        if sample_regime is not None:
            final_regime = sample_regime[:, -1]
        baseline_z = self.flow.forward_from_epsilon(
            epsilon, regime=sample_regime
        )["z"]
        expanded_action_z = fixed_action_z.expand(num_samples, -1)
        counterfactual_z = rollout_final_intervention(
            self.flow,
            epsilon=epsilon,
            baseline_z=baseline_z,
            intervention_node=self.intervention_node,
            intervention_z=expanded_action_z,
            final_regime=final_regime,
        )
        assert_counterfactual_invariants(
            self.flow,
            baseline_z=baseline_z,
            counterfactual_z=counterfactual_z,
            intervention_node=self.intervention_node,
            intervention_z=expanded_action_z,
        )

        outcome_index = self.flow.node_index[self.outcome_node]
        intervention_index = self.flow.node_index[self.intervention_node]
        baseline_outcome = self.decoder.decode_node(
            self.outcome_node, baseline_z[:, -1:, outcome_index]
        )
        counterfactual_outcome = self.decoder.decode_node(
            self.outcome_node, counterfactual_z[:, -1:, outcome_index]
        )
        decoded_action = self.decoder.decode_node(
            self.intervention_node,
            counterfactual_z[:, -1:, intervention_index],
        )
        decoded_baseline_action = self.decoder.decode_node(
            self.intervention_node,
            baseline_z[:, -1:, intervention_index],
        )
        baseline_outcome_np = self._physical_node(
            baseline_outcome, self.outcome_node
        )[:, 0]
        counterfactual_outcome_np = self._physical_node(
            counterfactual_outcome, self.outcome_node
        )[:, 0]
        decoded_action_np = self._physical_node(
            decoded_action, self.intervention_node
        )[:, 0]
        decoded_baseline_action_np = self._physical_node(
            decoded_baseline_action, self.intervention_node
        )[:, 0]

        outcome_channels = list(self.spec_by_name[self.outcome_node].channel_indices)
        factual_outcome = np.transpose(factual[:, :, outcome_channels], (0, 2, 1))
        control_outcome = np.transpose(control[:, :, outcome_channels], (0, 2, 1))
        if factual_outcome.shape[1] != 1:
            raise ValueError("RQ3 currently expects a one-channel EGT outcome node")
        observed_effect = observed_difference_in_differences(
            factual_outcome[:, 0], control_outcome[:, 0]
        )
        predicted_effect_samples = (
            counterfactual_outcome_np[:, 0] - baseline_outcome_np[:, 0]
        )
        effect_crps, zero_effect_crps = effect_crps_metrics(
            predicted_effect_samples, observed_effect
        )
        predicted_effect = predicted_effect_samples.mean(axis=0)
        sample_scalar_effect = predicted_effect_samples.mean(axis=1)
        effect_q05, effect_q95 = np.quantile(sample_scalar_effect, [0.05, 0.95])
        point_q05, point_q95 = np.quantile(
            predicted_effect_samples, [0.05, 0.95], axis=0
        )
        observed_scalar = float(observed_effect.mean())
        predicted_scalar = float(sample_scalar_effect.mean())
        observed_direct = (
            factual_outcome[-1, 0] - control_outcome[-1, 0]
        )
        requested_action = action_raw[channel_indices]
        action_decode_mae = float(
            np.abs(decoded_action_np - requested_action[None]).mean()
        )

        row = dict(pair.to_dict())
        row.update(
            {
                "pair_id": pair_id,
                "num_samples": num_samples,
                "observed_egt_effect": observed_scalar,
                "predicted_egt_effect": predicted_scalar,
                "predicted_egt_effect_std": float(sample_scalar_effect.std()),
                "predicted_egt_effect_q05": float(effect_q05),
                "predicted_egt_effect_q95": float(effect_q95),
                "egt_effect_absolute_error": abs(predicted_scalar - observed_scalar),
                "egt_effect_squared_error": (predicted_scalar - observed_scalar) ** 2,
                "egt_direction_agreement": int(
                    np.sign(predicted_scalar) == np.sign(observed_scalar)
                ),
                "effect_crps": effect_crps,
                "zero_effect_crps": zero_effect_crps,
                "egt_effect_interval_coverage_90": int(
                    effect_q05 <= observed_scalar <= effect_q95
                ),
                "egt_trajectory_mae": float(
                    np.abs(predicted_effect - observed_effect).mean()
                ),
                "zero_effect_trajectory_mae": float(np.abs(observed_effect).mean()),
                "egt_trajectory_interval_coverage_90": float(
                    np.mean((point_q05 <= observed_effect) & (observed_effect <= point_q95))
                ),
                "observed_direct_egt_contrast": float(observed_direct.mean()),
                "action_decode_mae": action_decode_mae,
            }
        )
        return {
            "row": row,
            "factual_chunk": np.transpose(factual, (0, 2, 1)),
            "control_chunk": np.transpose(control, (0, 2, 1)),
            "transition_intervention": np.transpose(
                factual[:, :, channel_indices], (0, 2, 1)
            ),
            "transition_outcome": factual_outcome,
            "factual_intervention": np.transpose(
                control[:, :, channel_indices], (0, 2, 1)
            ),
            "factual_outcome": control_outcome,
            "requested_action": requested_action,
            "decoded_action_samples": decoded_action_np,
            "decoded_baseline_action_samples": decoded_baseline_action_np,
            "baseline_outcome_samples": baseline_outcome_np,
            "counterfactual_outcome_samples": counterfactual_outcome_np,
            "predicted_effect_samples": predicted_effect_samples,
            "observed_effect": observed_effect,
        }


def _correlation(left: pd.Series, right: pd.Series, method: str) -> float:
    values = pd.DataFrame({"left": left, "right": right}).dropna()
    if method == "spearman":
        values = values.rank(method="average")
    elif method != "pearson":
        raise ValueError(f"Unknown correlation method {method!r}")
    if (
        len(values) < 2
        or values["left"].nunique() < 2
        or values["right"].nunique() < 2
    ):
        return float("nan")
    return float(np.corrcoef(values["left"], values["right"])[0, 1])


def aggregate_metrics(frame: pd.DataFrame) -> dict[str, float]:
    model_mae = float(frame["egt_trajectory_mae"].mean())
    zero_mae = float(frame["zero_effect_trajectory_mae"].mean())
    return {
        "num_pairs": float(len(frame)),
        "num_factual_runs": float(frame["factual_run_id"].nunique()),
        "direction_agreement": float(frame["egt_direction_agreement"].mean()),
        "effect_crps": float(frame["effect_crps"].mean()),
        "zero_effect_crps": float(frame["zero_effect_crps"].mean()),
        "predicted_effect_mean": float(frame["predicted_egt_effect"].mean()),
        "observed_effect_mean": float(frame["observed_egt_effect"].mean()),
        "effect_mae": float(frame["egt_effect_absolute_error"].mean()),
        "effect_rmse": float(math.sqrt(frame["egt_effect_squared_error"].mean())),
        "trajectory_mae": model_mae,
        "zero_effect_trajectory_mae": zero_mae,
        "trajectory_mae_improvement_over_zero": (
            float(1.0 - model_mae / zero_mae) if zero_mae > 0.0 else float("nan")
        ),
        "pearson_r": _correlation(
            frame["predicted_egt_effect"], frame["observed_egt_effect"], "pearson"
        ),
        "spearman_r": _correlation(
            frame["predicted_egt_effect"], frame["observed_egt_effect"], "spearman"
        ),
        "effect_interval_coverage_90": float(
            frame["egt_effect_interval_coverage_90"].mean()
        ),
        "trajectory_interval_coverage_90": float(
            frame["egt_trajectory_interval_coverage_90"].mean()
        ),
        "action_decode_mae": float(frame["action_decode_mae"].mean()),
    }


def cluster_bootstrap(
    frame: pd.DataFrame,
    replicates: int,
    seed: int,
) -> dict[str, dict[str, float | None]]:
    estimate = aggregate_metrics(frame)
    if replicates < 1:
        return {
            key: {"estimate": json_number(value), "ci95_low": None, "ci95_high": None}
            for key, value in estimate.items()
        }

    clusters = frame["factual_run_id"].drop_duplicates().to_numpy()
    rng = np.random.default_rng(seed)
    draws = {key: [] for key in estimate}
    for _ in range(replicates):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        bootstrap_frame = pd.concat(
            [frame.loc[frame["factual_run_id"] == cluster] for cluster in sampled],
            ignore_index=True,
        )
        metrics = aggregate_metrics(bootstrap_frame)
        for key, value in metrics.items():
            if math.isfinite(value):
                draws[key].append(value)

    result: dict[str, dict[str, float | None]] = {}
    for key, value in estimate.items():
        if key in {"num_pairs", "num_factual_runs"}:
            result[key] = {
                "estimate": json_number(value),
                "ci95_low": None,
                "ci95_high": None,
            }
            continue
        values = np.asarray(draws[key], dtype=float)
        low, high = (
            np.quantile(values, [0.025, 0.975])
            if len(values)
            else (float("nan"), float("nan"))
        )
        result[key] = {
            "estimate": json_number(value),
            "ci95_low": json_number(float(low)),
            "ci95_high": json_number(float(high)),
        }
    return result


def json_number(value: float) -> float | None:
    return float(value) if math.isfinite(float(value)) else None


def stitch_windows(windows: np.ndarray, stride_samples: int) -> np.ndarray:
    """Join ``[K,T]`` windows into one plotted trajectory."""

    if windows.ndim != 2:
        raise ValueError("windows must have shape [K,T]")
    if stride_samples < 1 or stride_samples > windows.shape[-1]:
        raise ValueError("stride_samples must be between 1 and window length")
    total_samples = windows.shape[-1] + (len(windows) - 1) * stride_samples
    signal = np.empty(total_samples, dtype=windows.dtype)
    for index, window in enumerate(windows):
        start = index * stride_samples
        signal[start : start + len(window)] = window
    return signal


def paper_result_figure(
    result: dict[str, object],
    sample_rate_hz: float,
    stride_samples: int,
) -> plt.Figure:
    """Plot baseline, observed-transition, and counterfactual trajectories."""

    factual_intervention = stitch_windows(
        np.asarray(result["factual_intervention"])[:, 0], stride_samples
    )
    factual_outcome = stitch_windows(
        np.asarray(result["factual_outcome"])[:, 0], stride_samples
    )
    transition_intervention = stitch_windows(
        np.asarray(result["transition_intervention"])[:, 0], stride_samples
    )
    transition_outcome = stitch_windows(
        np.asarray(result["transition_outcome"])[:, 0], stride_samples
    )
    requested_action = np.asarray(result["requested_action"])
    if requested_action.ndim != 2 or requested_action.shape[0] != 1:
        raise ValueError("RQ3 plotting expects a one-channel throttle intervention")
    requested_action = requested_action[0]
    counterfactual_outcome = np.asarray(result["counterfactual_outcome_samples"])[:, 0]
    factual_time = np.arange(len(factual_intervention)) / sample_rate_hz
    action_start_sample = len(factual_intervention) - requested_action.shape[-1]
    if action_start_sample < 1:
        raise ValueError("The intervention must follow at least one factual sample")
    action_time = np.concatenate(
        (
            np.asarray([(action_start_sample - 1) / sample_rate_hz]),
            (action_start_sample + np.arange(requested_action.shape[-1]))
            / sample_rate_hz,
        )
    )
    intervention_connected = np.concatenate(
        (
            np.asarray([factual_intervention[action_start_sample - 1]]),
            requested_action,
        )
    )
    counterfactual_connected = np.concatenate(
        (
            np.asarray([factual_outcome[action_start_sample - 1]]),
            counterfactual_outcome.mean(axis=0),
        )
    )

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(4.4, 3.35),
        sharex=True,
        gridspec_kw={"hspace": 0.08},
    )
    axes[0].plot(
        factual_time,
        factual_intervention,
        color=GROUND_TRUTH_COLOR,
        linewidth=PAPER_LINE_WIDTH,
    )
    axes[0].plot(
        factual_time,
        transition_intervention,
        color=REFERENCE_COLOR,
        linewidth=PAPER_LINE_WIDTH,
    )
    axes[0].plot(
        action_time,
        intervention_connected,
        color=INTERVENTION_COLOR,
        linewidth=PAPER_LINE_WIDTH,
    )
    axes[0].set_ylabel(r"$C$")

    # Plot the absolute counterfactual EGT state. The effect samples retained
    # above are still used for all matched-reference metrics.
    predicted_low, predicted_high = np.quantile(
        counterfactual_outcome, [0.05, 0.95], axis=0
    )
    predicted_low = np.concatenate(
        (np.asarray([factual_outcome[action_start_sample - 1]]), predicted_low)
    )
    predicted_high = np.concatenate(
        (np.asarray([factual_outcome[action_start_sample - 1]]), predicted_high)
    )
    axes[1].plot(
        factual_time,
        factual_outcome,
        color=GROUND_TRUTH_COLOR,
        linewidth=PAPER_LINE_WIDTH,
    )
    axes[1].plot(
        factual_time,
        transition_outcome,
        color=REFERENCE_COLOR,
        linewidth=PAPER_LINE_WIDTH,
    )
    axes[1].plot(
        action_time,
        counterfactual_connected,
        color=EFFECT_COLOR,
        linewidth=PAPER_LINE_WIDTH,
    )
    axes[1].fill_between(
        action_time,
        predicted_low,
        predicted_high,
        color=EFFECT_COLOR,
        alpha=0.14,
        linewidth=0.0,
    )
    axes[1].set_ylabel(r"$Y$")
    for axis in axes:
        axis.grid(alpha=0.18, linewidth=0.6)
        axis.margins(x=0.01)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    figure.subplots_adjust(left=0.17, right=0.985, bottom=0.11, top=0.985)
    return figure


def plot_result(
    result: dict[str, object],
    path: Path,
    sample_rate_hz: float,
    stride_samples: int,
) -> None:
    figure = paper_result_figure(result, sample_rate_hz, stride_samples)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(figure)


def initialize_wandb(
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[Any | None, Any | None]:
    """Initialize W&B before model/data loading so progress is immediately visible."""

    if args.wandb_mode == "disabled":
        return None, None
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError("W&B logging requested, but wandb is not installed") from exc

    configure_wandb_local_dirs(output_dir)
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = args.run_dir / checkpoint
    init_kwargs: dict[str, Any] = {
        "project": args.wandb_project,
        "name": (
            args.wandb_run_name
            or f"{args.run_dir.name}_rq3_full_chunk_connected"
        ),
        "mode": args.wandb_mode,
        "dir": str(output_dir.resolve()),
        "job_type": "counterfactual_evaluation",
        "tags": ["rq3", "counterfactual", "new-graph"],
        "config": {
            "source_run": str(args.run_dir.resolve()),
            "checkpoint": str(checkpoint.resolve()),
            "pairs_csv": str(args.pairs_csv.resolve()),
            "split": args.split,
            "intervention_node": args.intervention_node,
            "outcome_node": args.outcome_node,
            "num_samples": args.num_samples,
            "seed": args.seed,
            "bootstrap_replicates": args.bootstrap_replicates,
            "plot_ground_truth_color": GROUND_TRUTH_COLOR,
            "plot_reference_color": REFERENCE_COLOR,
            "plot_intervention_color": INTERVENTION_COLOR,
            "plot_effect_color": EFFECT_COLOR,
            "plot_line_width": PAPER_LINE_WIDTH,
            "plot_has_legend": False,
            "plot_layout": (
                "full baseline and matched-transition trajectories; red final-window "
                "throttle intervention and green EGT response connected to the last "
                "pre-intervention baseline sample"
            ),
        },
    }
    if args.wandb_entity:
        init_kwargs["entity"] = args.wandb_entity
    if args.wandb_group:
        init_kwargs["group"] = args.wandb_group
    run = wandb.init(**init_kwargs)
    run.summary["status"] = "initializing"
    run.summary["progress_stage"] = "starting"
    run.summary["progress_completed"] = 0
    run.log({"progress/completed": 0, "progress/fraction": 0.0})
    return wandb, run


def update_wandb_progress(
    run: Any | None,
    *,
    stage: str,
    completed: int,
    total: int,
) -> None:
    if run is None:
        return
    run.summary["progress_stage"] = stage
    run.summary["progress_completed"] = int(completed)
    run.summary["progress_total"] = int(total)
    run.log(
        {
            "progress/completed": int(completed),
            "progress/total": int(total),
            "progress/fraction": float(completed / total) if total else 0.0,
        }
    )


def wandb_plot_table(
    wandb: Any,
    results: list[dict[str, object]],
    plot_paths: list[Path | None],
) -> Any:
    columns = [
        "pair_index",
        "pair_id",
        "direction",
        "pre_regime",
        "factual_run_id",
        "baseline_run_id",
        "match_distance",
        "throttle_contrast",
        "observed_egt_effect",
        "predicted_egt_effect",
        "direction_agreement",
        "effect_crps",
        "zero_effect_crps",
        "effect_absolute_error",
        "action_decode_mae",
        "resulting_plot",
    ]
    table = wandb.Table(columns=columns)
    for index, (result, plot_path) in enumerate(
        zip(results, plot_paths, strict=True), start=1
    ):
        row = result["row"]
        table.add_data(
            index,
            row["pair_id"],
            row.get("direction", ""),
            row.get("pre_regime", ""),
            row["factual_run_id"],
            row["control_run_id"],
            float(row.get("match_distance", float("nan"))),
            float(row.get("throttle_contrast", float("nan"))),
            float(row["observed_egt_effect"]),
            float(row["predicted_egt_effect"]),
            int(row["egt_direction_agreement"]),
            float(row["effect_crps"]),
            float(row["zero_effect_crps"]),
            float(row["egt_effect_absolute_error"]),
            float(row["action_decode_mae"]),
            wandb.Image(str(plot_path)) if plot_path is not None else None,
        )
    return table


def _run_evaluation_body(
    args: argparse.Namespace,
    output_dir: Path,
    wandb_module: Any | None,
    wandb_run: Any | None,
) -> Path:
    if not args.pairs_csv.exists():
        raise FileNotFoundError(
            f"Pair CSV does not exist: {args.pairs_csv}. Run RQ3/prepare_pairs.py first."
        )
    pairs = selected_pairs(args.pairs_csv, args.require_reviewed)
    if args.max_pairs > 0:
        pairs = pairs.head(args.max_pairs).copy()

    plot_dir = output_dir / "plots"

    update_wandb_progress(
        wandb_run, stage="loading_model", completed=0, total=len(pairs)
    )
    evaluator = RQ3CounterfactualEvaluator(
        run_dir=args.run_dir,
        checkpoint=args.checkpoint,
        split=args.split,
        device=args.device,
        intervention_node=args.intervention_node,
        outcome_node=args.outcome_node,
    )
    update_wandb_progress(
        wandb_run, stage="evaluating_pairs", completed=0, total=len(pairs)
    )
    results = []
    plot_paths: list[Path | None] = []
    for index, (_, pair) in enumerate(pairs.iterrows(), start=1):
        result = evaluator.evaluate_pair(pair, args.num_samples, args.seed)
        results.append(result)
        should_plot = args.max_plots <= 0 or index <= args.max_plots
        plot_path = plot_dir / f"pair_{index:03d}.png" if should_plot else None
        if plot_path is not None:
            plot_result(
                result,
                plot_path,
                evaluator.config.sample_rate_hz,
                evaluator.geometry.stride_samples,
            )
        plot_paths.append(plot_path)
        if (
            index == 1
            or index == len(pairs)
            or index % args.wandb_progress_every == 0
        ):
            update_wandb_progress(
                wandb_run,
                stage="evaluating_pairs",
                completed=index,
                total=len(pairs),
            )
        print(f"[RQ3] evaluated pair {index}/{len(pairs)}: {pair['event_id']}", flush=True)

    frame = pd.DataFrame([result["row"] for result in results])
    frame.to_csv(output_dir / "pair_metrics.csv", index=False)
    group_rows = []
    for columns in (("direction",), ("pre_regime",), ("pre_regime", "direction")):
        grouper = columns[0] if len(columns) == 1 else list(columns)
        for group_values, group in frame.groupby(grouper, dropna=False):
            if not isinstance(group_values, tuple):
                group_values = (group_values,)
            row = {name: value for name, value in zip(columns, group_values)}
            row["grouping"] = "+".join(columns)
            row.update(aggregate_metrics(group))
            group_rows.append(row)
    pd.DataFrame(group_rows).to_csv(output_dir / "group_metrics.csv", index=False)

    np.savez_compressed(
        output_dir / "counterfactual_results.npz",
        pair_ids=np.asarray([result["row"]["pair_id"] for result in results]),
        factual_chunks=np.stack([result["factual_chunk"] for result in results]),
        control_chunks=np.stack([result["control_chunk"] for result in results]),
        requested_actions=np.stack([result["requested_action"] for result in results]),
        decoded_action_samples=np.stack(
            [result["decoded_action_samples"] for result in results]
        ),
        baseline_outcome_samples=np.stack(
            [result["baseline_outcome_samples"] for result in results]
        ),
        counterfactual_outcome_samples=np.stack(
            [result["counterfactual_outcome_samples"] for result in results]
        ),
        predicted_effect_samples=np.stack(
            [result["predicted_effect_samples"] for result in results]
        ),
        observed_effects=np.stack([result["observed_effect"] for result in results]),
        channel_names=np.asarray(evaluator.channels),
    )

    aggregate = cluster_bootstrap(frame, args.bootstrap_replicates, args.seed)
    summary = {
        "research_question": (
            "Do the physics-informed causal graph and learned structural mechanisms "
            "produce EGT responses to throttle interventions that agree in direction "
            "and magnitude with observed transition contrasts?"
        ),
        "checkpoint": str(evaluator.checkpoint_path.resolve()),
        "config": str(Path(evaluator.saved["graph_path"]).resolve()),
        "pairs_csv": str(args.pairs_csv.resolve()),
        "split": args.split,
        "seed": args.seed,
        "num_samples": args.num_samples,
        "bootstrap_replicates": args.bootstrap_replicates,
        "intervention_node": args.intervention_node,
        "outcome_node": args.outcome_node,
        "action_window": evaluator.geometry.chunk_length,
        "method": {
            "abduction": "baseline innovation posterior",
            "action": (
                "transition throttle window encoded and structurally mapped under "
                "the posterior-mean baseline history, then clamped at the final window"
            ),
            "prediction": (
                "final descendants recomputed with the same sampled baseline innovations"
            ),
            "observed_reference": (
                "matched transition-versus-baseline EGT difference-in-differences"
            ),
            "uncertainty": "posterior counterfactual draws with a fixed throttle action",
        },
        "scientific_scope": (
            "The matched observed contrast is an observational proxy, not an observed "
            "unit-level counterfactual or proof of causal identifiability."
        ),
        "checks": (
            "node-local action encoding, fixed action state, unchanged history, and "
            "unchanged final non-descendants"
        ),
        "plotting": {
            "layout": (
                "full baseline and matched observed transition trajectories with "
                "connected final-window throttle intervention and counterfactual "
                "EGT response"
            ),
            "ground_truth_color": GROUND_TRUTH_COLOR,
            "reference_color": REFERENCE_COLOR,
            "intervention_color": INTERVENTION_COLOR,
            "effect_color": EFFECT_COLOR,
            "line_width": PAPER_LINE_WIDTH,
            "legend": False,
            "plotted_pairs": int(sum(path is not None for path in plot_paths)),
        },
        "aggregate": aggregate,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")

    if wandb_run is not None:
        if wandb_module is None:
            raise RuntimeError("W&B run exists without its module")
        update_wandb_progress(
            wandb_run,
            stage="uploading_resulting_plots",
            completed=len(results),
            total=len(results),
        )
        resulting_plots = wandb_plot_table(
            wandb_module, results, plot_paths
        )
        wandb_payload: dict[str, Any] = {"resulting_plots": resulting_plots}
        for metric, values in aggregate.items():
            estimate = values["estimate"]
            if estimate is not None:
                wandb_payload[f"aggregate/{metric}"] = estimate
        wandb_run.log(wandb_payload)
        wandb_run.summary["status"] = "complete"
        wandb_run.summary["resulting_plot_count"] = int(
            sum(path is not None for path in plot_paths)
        )
        wandb_run.summary["matched_pair_count"] = int(len(results))
        wandb_run.summary["results_directory"] = str(output_dir.resolve())
        update_wandb_progress(
            wandb_run,
            stage="complete",
            completed=len(results),
            total=len(results),
        )
    print(json.dumps(summary, indent=2, allow_nan=False))
    print(f"[RQ3 metrics] {output_dir / 'pair_metrics.csv'}")
    print(f"[RQ3 summary] {output_dir / 'summary.json'}")
    return output_dir


def run_evaluation(args: argparse.Namespace) -> Path:
    if args.num_samples < 1:
        raise ValueError("--num-samples must be positive")
    if args.bootstrap_replicates < 0:
        raise ValueError("--bootstrap-replicates must be nonnegative")
    if args.max_plots < 0:
        raise ValueError("--max-plots must be nonnegative")
    if args.wandb_progress_every < 1:
        raise ValueError("--wandb-progress-every must be positive")

    output_dir = args.output_dir or Path(
        "outputs/RQ3"
    ) / f"{args.run_dir.name}_counterfactuals"
    output_dir.mkdir(parents=True, exist_ok=True)

    wandb_module, wandb_run = initialize_wandb(args, output_dir)
    completed = False
    try:
        result = _run_evaluation_body(
            args, output_dir, wandb_module, wandb_run
        )
        completed = True
        return result
    except Exception:
        if wandb_run is not None:
            wandb_run.summary["status"] = "failed"
        raise
    finally:
        if wandb_run is not None:
            wandb_run.finish(exit_code=0 if completed else 1)


def main(argv: list[str] | None = None) -> None:
    run_evaluation(parse_args(argv))


if __name__ == "__main__":
    main()
