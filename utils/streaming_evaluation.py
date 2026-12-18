"""Whole-file masked-prediction metrics and gated rollout traces.

Training uses oversampled chunks because that is useful for optimization. This
module measures how the masked target mechanism behaves when complete files
arrive chronologically. Clean and gated evaluation both use the checkpoint's
training transition stride and retain only each window's newly arrived tail.

The clean checkpoint metric uses factual parents and history. W&B figures use a
second path that calls the sequential selected-state gate,
retaining only newly arrived samples from overlapping rolling windows.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader

from utils.anomaly_persistence import consecutive_persistence
from utils.numerical_checks import assert_finite, numerical_context
from utils.masked_reconstruction_eval import (
    MaskedReconstructionEvaluator,
    validate_interval_levels,
)


GATED_THRESHOLD_PERCENTILES = (95.0, 99.0, 99.5)
GATED_PERSISTENCE_WINDOWS = (5, 10)


def evaluate_streaming_split(
    evaluator: MaskedReconstructionEvaluator,
    split: str,
    num_samples: int,
    batch_size: int,
    interval_levels: Iterable[float] = (0.5, 0.9),
    seed_offset: int = 0,
    file_paths: Iterable[str | Path] | None = None,
) -> dict:
    """Evaluate one split as independent chronological file streams.

    The returned dictionary contains compact split metrics plus one full trace
    per file. Trace arrays stay in memory only long enough to build W&B figures;
    Monte Carlo draws are reduced immediately to medians, intervals, and CRPS.
    """

    levels = validate_interval_levels(interval_levels)
    required_levels = {0.5, 0.9}
    if not required_levels.issubset(set(levels)):
        raise ValueError(
            "Streaming evaluation interval_levels must include 0.5 and 0.9"
        )
    stride_samples = int(evaluator.transition_stride_samples)
    evaluator.validate_sampling_options(
        num_samples=num_samples,
        streaming_stride_samples=stride_samples,
        batch_size=batch_size,
    )

    if file_paths is None:
        split_dir = evaluator.config.data_dir / split
        paths = sorted(split_dir.glob("*.txt"))
    else:
        paths = sorted(Path(path) for path in file_paths)
    if not paths:
        raise FileNotFoundError(
            f"No telemetry files found for streaming split {split!r}"
        )

    # Recreate the same random stream on every validation epoch. Holding the
    # prior draws fixed makes metric changes attributable to model weights,
    # rather than Monte Carlo noise. Test uses a distinct seed offset.
    generator = evaluator.new_sampling_generator(seed_offset=seed_offset)
    evaluator.encoder.eval()
    evaluator.affine_scm_flow.eval()
    evaluator.temporal_prior.eval()
    evaluator.decoder.eval()

    files = [
        _evaluate_streaming_file(
            evaluator=evaluator,
            file_path=path,
            num_samples=num_samples,
            batch_size=batch_size,
            streaming_stride_samples=stride_samples,
            interval_levels=levels,
            generator=generator,
        )
        for path in paths
    ]
    metrics = _metrics_with_standardized_crps(evaluator, files, levels)
    return {
        "evaluation_mode": "teacher_forced_predictor",
        "contemporaneous": getattr(evaluator.config, "contemporaneous", True),
        "split": split,
        "stride_samples": stride_samples,
        "stride_seconds": float(
            stride_samples / evaluator.config.sample_rate_hz
        ),
        "window_samples": int(evaluator.train_dataset.window_samples),
        "num_samples": int(num_samples),
        "interval_levels": levels,
        "target_names": evaluator.target_channel_names,
        "metrics": metrics,
        "files": files,
    }


def evaluate_gated_rollout_split(
    evaluator: MaskedReconstructionEvaluator,
    split: str,
    window_gate_thresholds: dict[str, float],
    num_samples: int,
    threshold_percentile: float | None = None,
    persistence_windows: Iterable[int] = GATED_PERSISTENCE_WINDOWS,
    interval_levels: Iterable[float] = (0.5, 0.9),
    seed_offset: int = 10_000,
    file_paths: Iterable[str | Path] | None = None,
) -> dict:
    """Run a sequential selected-state rollout for anomaly evaluation.

    Every file is initialized once and then evaluated one rolling window at a
    time. Only each window's newly arrived tail is retained, matching the
    chronological online scoring. Median normalized-CRPS gate
    decisions are counted across consecutive windows for persistent alerts.
    """

    levels = validate_interval_levels(interval_levels)
    required_levels = {0.5, 0.9}
    if not required_levels.issubset(set(levels)):
        raise ValueError(
            "Streaming evaluation interval_levels must include 0.5 and 0.9"
        )
    stride_samples = int(evaluator.transition_stride_samples)
    persistence_values = tuple(int(value) for value in persistence_windows)
    if not persistence_values or any(value < 1 for value in persistence_values):
        raise ValueError("persistence_windows values must be >= 1")
    if len(set(persistence_values)) != len(persistence_values):
        raise ValueError("persistence_windows values must be unique")
    evaluator.validate_sampling_options(
        num_samples=num_samples,
        streaming_stride_samples=stride_samples,
        batch_size=1,
    )

    if file_paths is None:
        split_dir = evaluator.config.data_dir / split
        paths = sorted(split_dir.glob("*.txt"))
    else:
        paths = sorted(Path(path) for path in file_paths)
    if not paths:
        raise FileNotFoundError(
            f"No telemetry files found for streaming split {split!r}"
        )

    evaluator.encoder.eval()
    evaluator.affine_scm_flow.eval()
    evaluator.temporal_prior.eval()
    evaluator.decoder.eval()

    files = []
    for file_index, path in enumerate(paths):
        files.append(
            _evaluate_gated_rollout_file(
                evaluator=evaluator,
                file_path=path,
                window_gate_thresholds=window_gate_thresholds,
                num_samples=num_samples,
                streaming_stride_samples=stride_samples,
                persistence_windows=persistence_values,
                interval_levels=levels,
                generator=evaluator.new_sampling_generator(
                    seed_offset=seed_offset + file_index
                ),
            )
        )

    metrics = _metrics_with_standardized_crps(evaluator, files, levels)
    anomaly_flag_counts = _aggregate_anomaly_flag_counts(
        files,
        evaluator.target_channel_names,
        persistence_values,
    )
    return {
        "evaluation_mode": "gated_selected_state_rollout",
        "contemporaneous": getattr(evaluator.config, "contemporaneous", True),
        "split": split,
        "stride_samples": stride_samples,
        "stride_seconds": float(
            stride_samples / evaluator.config.sample_rate_hz
        ),
        "window_samples": int(evaluator.train_dataset.window_samples),
        "num_samples": int(num_samples),
        "interval_levels": levels,
        "target_names": evaluator.target_channel_names,
        "threshold_percentile": (
            None if threshold_percentile is None else float(threshold_percentile)
        ),
        "window_gate_thresholds": {
            name: float(window_gate_thresholds[name])
            for name in evaluator.target_channel_names
        },
        "persistence_windows": persistence_values,
        "anomaly_flag_counts": anomaly_flag_counts,
        "metrics": metrics,
        "files": files,
    }


@torch.no_grad()
def _evaluate_streaming_file(
    evaluator: MaskedReconstructionEvaluator,
    file_path: Path,
    num_samples: int,
    batch_size: int,
    streaming_stride_samples: int,
    interval_levels: tuple[float, ...],
    generator: torch.Generator,
) -> dict:
    """Evaluate cadence-matched transitions, scoring each physical sample once."""

    window_samples = evaluator.train_dataset.window_samples
    dataset = evaluator.make_streaming_dataset(
        file_path=file_path,
        streaming_stride_samples=streaming_stride_samples,
    )
    if len(dataset) < 2:
        raise ValueError(
            f"{file_path.name} does not contain a complete streaming transition"
        )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    median_parts: list[np.ndarray] = []
    crps_parts: list[np.ndarray] = []
    index_parts: list[np.ndarray] = []
    interval_parts: dict[int, dict[str, list[np.ndarray]]] = {
        int(round(level * 100)): {"lower": [], "upper": []}
        for level in interval_levels
    }
    previous_batch_last_z: torch.Tensor | None = None

    for batch_index, batch in enumerate(loader):
        x_all = batch["x"].to(evaluator.device, non_blocking=True)
        regime_all = batch["regime"]
        center_sec_all = batch["center_sec"]
        sample_indices_all = batch["sample_indices"]
        window_offset = batch_index * batch_size
        with numerical_context(file_path, window_offset):
            current_z_all = evaluator.encode_observed_sequence(
                x_all,
                regime=regime_all,
                initial_state=previous_batch_last_z,
            )

        if previous_batch_last_z is None:
            # File window zero initializes state. When the first loader batch has
            # more rows, rows 1..B-1 can immediately use their preceding encoded
            # observation as state.
            if x_all.shape[0] == 1:
                previous_batch_last_z = current_z_all[-1:].detach()
                continue
            x_current = x_all[1:]
            current_z = current_z_all[1:]
            previous_z = current_z_all[:-1]
            current_regime = regime_all[1:]
            current_center_sec = center_sec_all[1:]
            sample_indices = sample_indices_all[1:]
        else:
            # The first row in this loader batch follows the last row of the
            # preceding batch. Remaining rows use their immediate in-batch
            # predecessor. This batching changes throughput, not state semantics.
            x_current = x_all
            current_z = current_z_all
            previous_z = torch.cat(
                (previous_batch_last_z, current_z_all[:-1]),
                dim=0,
            )
            current_regime = regime_all
            current_center_sec = center_sec_all
            sample_indices = sample_indices_all

        with numerical_context(file_path, window_offset + int(previous_batch_last_z is None)):
            result = evaluator.sample_encoded_transitions(
                x_current=x_current,
                current_z_observed=current_z,
                previous_z_observed=previous_z,
                current_regime=current_regime,
                num_samples=num_samples,
                interval_levels=interval_levels,
                generator=generator,
                current_center_sec=current_center_sec,
            )

        # Only the newly arrived tail is retained. This reduces to the full
        # current window when stride equals context length and avoids duplicate
        # physical samples for every overlapping configuration.
        tail_start = window_samples - streaming_stride_samples
        median_parts.append(
            result["median"][..., tail_start:].permute(0, 2, 1).numpy()
        )
        crps_parts.append(
            result["crps"][..., tail_start:].permute(0, 2, 1).numpy()
        )
        index_parts.append(sample_indices[:, tail_start:].numpy())
        for level_index, level in enumerate(interval_levels):
            label = int(round(level * 100))
            interval_parts[label]["lower"].append(
                result["intervals"][level_index, 0, ..., tail_start:]
                .permute(0, 2, 1)
                .numpy()
            )
            interval_parts[label]["upper"].append(
                result["intervals"][level_index, 1, ..., tail_start:]
                .permute(0, 2, 1)
                .numpy()
            )

        # State is updated with the causal trajectory built from observed
        # posterior-mean noise. Sampled masked states are never fed back.
        previous_batch_last_z = current_z_all[-1:].detach()

    flat_indices = np.concatenate(index_parts, axis=0).reshape(-1)
    if np.unique(flat_indices).size != flat_indices.size:
        raise RuntimeError(
            "Streaming evaluation scored a physical sample more than once"
        )

    target_indices = np.asarray(evaluator.target_channel_indices, dtype=np.int64)
    actual = dataset.raw_x[:, target_indices].astype(np.float32, copy=True)
    trace_shape = actual.shape
    median = np.full(trace_shape, np.nan, dtype=np.float32)
    crps = np.full(trace_shape, np.nan, dtype=np.float32)
    median[flat_indices] = np.concatenate(median_parts, axis=0).reshape(
        -1, len(target_indices)
    )
    crps[flat_indices] = np.concatenate(crps_parts, axis=0).reshape(
        -1, len(target_indices)
    )

    intervals: dict[int, dict[str, np.ndarray]] = {}
    for label, bounds in interval_parts.items():
        lower = np.full(trace_shape, np.nan, dtype=np.float32)
        upper = np.full(trace_shape, np.nan, dtype=np.float32)
        lower[flat_indices] = np.concatenate(bounds["lower"], axis=0).reshape(
            -1, len(target_indices)
        )
        upper[flat_indices] = np.concatenate(bounds["upper"], axis=0).reshape(
            -1, len(target_indices)
        )
        intervals[label] = {"lower": lower, "upper": upper}

    file_result = {
        "file": file_path.name,
        "run_id": file_path.stem,
        "time_sec": dataset.elapsed_sec.astype(np.float32, copy=True),
        "actual": actual,
        "median": median,
        "crps": crps,
        "intervals": intervals,
        "scored_windows": len(dataset) - 1,
        "scored_time_samples": int(flat_indices.size),
        "initialization_samples": int(window_samples),
        "trailing_unscored_samples": int(len(actual) - flat_indices[-1] - 1),
    }
    file_result["metrics"] = _checked_file_metrics(evaluator, file_result, flat_indices, interval_levels)
    return file_result


@torch.no_grad()
def _evaluate_gated_rollout_file(
    evaluator: MaskedReconstructionEvaluator,
    file_path: Path,
    window_gate_thresholds: dict[str, float],
    num_samples: int,
    streaming_stride_samples: int,
    persistence_windows: tuple[int, ...],
    interval_levels: tuple[float, ...],
    generator: torch.Generator,
) -> dict:
    """Roll one file forward through the live selected-state gate."""

    dataset = evaluator.make_streaming_dataset(
        file_path=file_path,
        streaming_stride_samples=streaming_stride_samples,
    )
    if len(dataset) < 2:
        raise ValueError(
            f"{file_path.name} does not contain a complete streaming transition"
        )

    target_indices = np.asarray(evaluator.target_channel_indices, dtype=np.int64)
    actual = dataset.raw_x[:, target_indices].astype(np.float32, copy=True)
    trace_shape = actual.shape
    median = np.full(trace_shape, np.nan, dtype=np.float32)
    crps = np.full(trace_shape, np.nan, dtype=np.float32)
    intervals = {
        int(round(level * 100)): {
            "lower": np.full(trace_shape, np.nan, dtype=np.float32),
            "upper": np.full(trace_shape, np.nan, dtype=np.float32),
        }
        for level in interval_levels
    }

    initialized = evaluator.initialize_streaming_step(dataset)
    previous_z_selected = initialized["selected_z"].detach()
    scored_indices: list[int] = []
    gated_window_flags: list[list[bool]] = []
    spec_by_name = {spec.name: spec for spec in evaluator.node_specs}

    for step_index in range(1, len(dataset)):
        result = evaluator.predict_streaming_step(
            dataset=dataset,
            step_index=step_index,
            previous_z_selected=previous_z_selected,
            window_gate_thresholds=window_gate_thresholds,
            num_samples=num_samples,
            interval_levels=interval_levels,
            generator=generator,
        )
        previous_z_selected = result["selected_z"].detach()
        gated_window_flags.append(
            [
                bool(result["gated_node_flags"][node_name])
                for node_name in evaluator.target_node_names
                for _ in spec_by_name[node_name].channels
            ]
        )

        tail_start = int(result["new_tail_start_offset"])
        sample_indices = np.asarray(result["sample_indices"], dtype=np.int64)
        new_indices = sample_indices[tail_start:]
        if new_indices.size != streaming_stride_samples:
            raise RuntimeError("Gated rollout returned an invalid new-tail length")
        scored_indices.extend(new_indices.tolist())

        median[new_indices] = np.asarray(result["median"], dtype=np.float32)[
            tail_start:
        ]
        crps[new_indices] = np.asarray(result["crps"], dtype=np.float32)[tail_start:]
        for level in interval_levels:
            label = int(round(level * 100))
            payload = result["intervals"][str(label)]
            intervals[label]["lower"][new_indices] = np.asarray(
                payload["lower"], dtype=np.float32
            )[tail_start:]
            intervals[label]["upper"][new_indices] = np.asarray(
                payload["upper"], dtype=np.float32
            )[tail_start:]

    flat_indices = np.asarray(scored_indices, dtype=np.int64)
    if np.unique(flat_indices).size != flat_indices.size:
        raise RuntimeError("Gated rollout scored a physical sample more than once")

    file_result = {
        "file": file_path.name,
        "run_id": file_path.stem,
        "time_sec": dataset.elapsed_sec.astype(np.float32, copy=True),
        "actual": actual,
        "median": median,
        "crps": crps,
        "intervals": intervals,
        "scored_windows": len(dataset) - 1,
        "scored_time_samples": int(flat_indices.size),
        "initialization_samples": int(evaluator.train_dataset.window_samples),
        "trailing_unscored_samples": int(len(actual) - flat_indices[-1] - 1),
    }
    file_result["metrics"] = _checked_file_metrics(evaluator, file_result, flat_indices, interval_levels)
    file_result["anomaly_flag_counts"] = _anomaly_flag_counts_from_window_flags(
        window_flags=np.asarray(gated_window_flags, dtype=bool),
        target_names=evaluator.target_channel_names,
        persistence_windows=persistence_windows,
    )
    return file_result


def _anomaly_flag_counts_from_window_flags(
    window_flags: np.ndarray,
    target_names: tuple[str, ...],
    persistence_windows: tuple[int, ...],
) -> dict[str, dict]:
    """Count persistent gated windows for one independently reset file."""

    raw_flags = np.asarray(window_flags, dtype=bool)
    if raw_flags.ndim != 2 or raw_flags.shape[1] != len(target_names):
        raise ValueError(
            "window_flags must have shape [windows, target_channels]"
        )

    counts: dict[str, dict] = {}
    for required in persistence_windows:
        persistent, _, _ = consecutive_persistence(
            raw_flags,
            required_steps=required,
        )
        by_target = {
            name: int(persistent[:, index].sum())
            for index, name in enumerate(target_names)
        }
        counts[str(required)] = {
            "by_target": by_target,
            "total_node_flags": int(persistent.sum()),
            "any_target_flagged_windows": int(persistent.any(axis=1).sum()),
        }
    return counts


def _aggregate_anomaly_flag_counts(
    files: list[dict],
    target_names: tuple[str, ...],
    persistence_windows: tuple[int, ...],
) -> dict[str, dict]:
    """Sum per-file persistent flags after resetting streaks at file bounds."""

    aggregate: dict[str, dict] = {}
    for required in persistence_windows:
        key = str(required)
        by_target = {
            name: int(
                sum(item["anomaly_flag_counts"][key]["by_target"][name] for item in files)
            )
            for name in target_names
        }
        aggregate[key] = {
            "by_target": by_target,
            "total_node_flags": int(
                sum(item["anomaly_flag_counts"][key]["total_node_flags"] for item in files)
            ),
            "any_target_flagged_windows": int(
                sum(
                    item["anomaly_flag_counts"][key]["any_target_flagged_windows"]
                    for item in files
                )
            ),
        }
    return aggregate


def _metrics_with_standardized_crps(
    evaluator: MaskedReconstructionEvaluator,
    files: list[dict],
    interval_levels: tuple[float, ...],
) -> dict[str, float | int]:
    """Aggregate traces and add an equal-channel standardized CRPS."""

    metrics = _aggregate_split_metrics(
        files,
        evaluator.target_channel_names,
        interval_levels,
    )
    # Physical CRPS is retained per sensor. Dividing by train-only channel
    # scales makes the aggregate comparable across differently scaled sensors.
    target_stds = np.asarray(
        evaluator.train_dataset.std[list(evaluator.target_channel_indices)],
        dtype=np.float64,
    )
    standardized_target_crps = [
        float(metrics[f"{name}/crps"]) / float(std)
        for name, std in zip(
            evaluator.target_channel_names,
            target_stds,
            strict=True,
        )
    ]
    metrics["standardized_crps"] = float(np.mean(standardized_target_crps))
    _assert_finite_metrics(metrics, files, evaluator.target_channel_names,
                           evaluator.channel_nodes(evaluator.target_channel_indices))
    return metrics


def _assert_finite_metrics(metrics, files, target_names, nodes):
    for name, value in metrics.items():
        if not np.isfinite(value):
            # A reduction can overflow even when every individual square is
            # finite. Such an aggregate has no single first bad sample; report
            # the largest prediction error explicitly as a diagnostic location.
            candidates = []
            for item in files:
                error = np.abs(item["median"] - item["actual"])
                if "/" in name:
                    channel = target_names.index(name.split("/", 1)[0])
                    error = error[:, channel:channel + 1]
                else:
                    channel = 0
                row, column = np.unravel_index(np.nanargmax(error), error.shape)
                stride = item["scored_time_samples"] // item["scored_windows"]
                window = 1 + (row - item["initialization_samples"]) // stride
                candidates.append((float(error[row, column]), item["file"], window, channel + column))
            _, file_path, window, channel = max(candidates)
            raise AssertionError(
                f"Non-finite reduction tensor={name}; largest prediction error: "
                f"file={file_path}; window={window} (zero-based); "
                f"node={nodes[channel]}; channel={target_names[channel]}"
            )


def _checked_file_metrics(evaluator, item, indices, levels):
    """Check every expected scored sample before the reducer can omit NaNs."""
    node_by_channel = {index: spec.name for spec in evaluator.node_specs for index in spec.channel_indices}
    nodes = tuple(node_by_channel[index] for index in evaluator.target_channel_indices)
    stride = item["scored_time_samples"] // item["scored_windows"]

    def windows(values):
        return values[indices].reshape(-1, stride, len(nodes)).transpose(0, 2, 1)

    with numerical_context(item["file"], 1):
        for name in ("actual", "median", "crps"):
            assert_finite(windows(item[name]), name, nodes)
        for level, bounds in item["intervals"].items():
            for bound, values in bounds.items():
                assert_finite(windows(values), f"{bound}_{level}", nodes)
        with np.errstate(over="ignore", invalid="ignore"):
            error = windows(item["median"]) - windows(item["actual"])
            assert_finite(error, "prediction_error", nodes)
            assert_finite(np.square(error), "squared_prediction_error", nodes)
    metrics = _metrics_from_traces(item, evaluator.target_channel_names, levels)
    _assert_finite_metrics(metrics, [item], evaluator.target_channel_names, nodes)
    return metrics


def _metrics_from_traces(
    file_result: dict,
    target_names: tuple[str, ...],
    interval_levels: tuple[float, ...],
) -> dict[str, float]:
    """Reduce one file's scored samples to physical-unit scalar metrics."""

    valid = np.isfinite(file_result["crps"])
    actual = file_result["actual"]
    median = file_result["median"]
    error = median - actual

    def reduce_mask(mask: np.ndarray) -> dict[str, float]:
        values = error[mask]
        metrics = {
            "crps": float(np.mean(file_result["crps"][mask])),
            "masked_reconstruction_mae": float(np.mean(np.abs(values))),
            "masked_reconstruction_mse": float(np.mean(np.square(values))),
            "masked_reconstruction_rmse": float(np.sqrt(np.mean(np.square(values)))),
        }
        for level in interval_levels:
            label = int(round(level * 100))
            lower = file_result["intervals"][label]["lower"]
            upper = file_result["intervals"][label]["upper"]
            metrics[f"coverage_{label}"] = float(
                np.mean((actual[mask] >= lower[mask]) & (actual[mask] <= upper[mask]))
            )
            metrics[f"interval_width_{label}"] = float(
                np.mean(upper[mask] - lower[mask])
            )
        return metrics

    metrics = reduce_mask(valid)
    for target_index, target_name in enumerate(target_names):
        target_valid = valid[:, target_index]
        target_mask = np.zeros_like(valid)
        target_mask[:, target_index] = target_valid
        for key, value in reduce_mask(target_mask).items():
            metrics[f"{target_name}/{key}"] = value
    return metrics


def _aggregate_split_metrics(
    files: list[dict],
    target_names: tuple[str, ...],
    interval_levels: tuple[float, ...],
) -> dict[str, float | int]:
    """Return micro sample metrics and macro equal-file counterparts."""

    combined = {
        "actual": np.concatenate([item["actual"] for item in files], axis=0),
        "median": np.concatenate([item["median"] for item in files], axis=0),
        "crps": np.concatenate([item["crps"] for item in files], axis=0),
        "intervals": {
            int(round(level * 100)): {
                bound: np.concatenate(
                    [
                        item["intervals"][int(round(level * 100))][bound]
                        for item in files
                    ],
                    axis=0,
                )
                for bound in ("lower", "upper")
            }
            for level in interval_levels
        },
    }
    metrics: dict[str, float | int] = _metrics_from_traces(
        combined,
        target_names,
        interval_levels,
    )
    scalar_keys = tuple(metrics)
    for key in scalar_keys:
        metrics[f"{key}_file_macro"] = float(
            np.mean([item["metrics"][key] for item in files])
        )
    metrics.update(
        {
            "files": len(files),
            "scored_windows": int(sum(item["scored_windows"] for item in files)),
            "scored_time_samples": int(
                sum(item["scored_time_samples"] for item in files)
            ),
            "scored_target_values": int(np.isfinite(combined["crps"]).sum()),
        }
    )
    return metrics
