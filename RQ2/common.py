#!/usr/bin/env python3
"""Run the RQ2 window-level and persistent anomaly evaluations."""

from __future__ import annotations

import argparse
import json
import math
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from data.wr_state_space_dataset import ID_TO_REGIME
from utils.masked_reconstruction_eval import MaskedReconstructionEvaluator
from utils.training import configure_wandb_local_dirs


ANOMALY_TYPES = ("zero", "gaussian", "positive_bias", "negative_bias")
DEFAULT_SEEDS = tuple(range(10))
DEFAULT_NUM_SAMPLES = 100
DEFAULT_THRESHOLD_PERCENTILES = (95.0, 99.0, 99.5)
DEFAULT_STATS = Path("outputs/val_based/regime_channel_statistics.json")
DEFAULT_OUTPUT_ROOT = Path("outputs/RQ2")
WANDB_PROJECT = "rq2_wr_icm_flow_new_graph"


def stable_seed(seed: int, *labels: object) -> int:
    """Derive a repeatable 32-bit seed without Python's randomized hash."""

    value = int(seed) & 0xFFFFFFFF
    for label in labels:
        value = zlib.crc32(str(label).encode("utf-8"), value)
    return value


def load_regime_std(path: str | Path, channels: Sequence[str]) -> np.ndarray:
    """Load validation standard deviations as [regime, channel]."""

    with Path(path).open("r", encoding="utf-8") as handle:
        artifact = json.load(handle)
    if artifact.get("source", {}).get("split") != "val":
        raise ValueError("RQ2 corruption scales must be estimated from the val split")
    stored = set(artifact["channel_order"])
    missing = [channel for channel in channels if channel not in stored]
    if missing:
        raise ValueError(f"Validation statistics are missing channels: {missing}")
    values = np.asarray(
        [
            [
                artifact["regimes"][ID_TO_REGIME[regime_id]]["channels"][channel]["std"]
                for channel in channels
            ]
            for regime_id in sorted(ID_TO_REGIME)
        ],
        dtype=np.float32,
    )
    if not np.isfinite(values).all() or bool((values < 0.0).any()):
        raise ValueError(
            "Validation standard deviations must be finite and nonnegative"
        )
    return values


def corrupt_window(
    window: torch.Tensor,
    *,
    channel_index: int,
    regime_id: int,
    anomaly_type: str,
    regime_std: np.ndarray,
    normalization_mean: np.ndarray,
    normalization_std: np.ndarray,
    normalized: bool,
    rng: np.random.Generator,
) -> bool:
    """Corrupt one channel in-place and return whether its values changed."""

    if anomaly_type not in ANOMALY_TYPES:
        raise ValueError(f"Unknown anomaly type: {anomaly_type!r}")
    physical = (
        window[channel_index].detach().cpu().numpy().astype(np.float32, copy=True)
    )
    if normalized:
        physical = physical * float(normalization_std[channel_index]) + float(
            normalization_mean[channel_index]
        )
    clean = physical.copy()
    scale = float(regime_std[regime_id, channel_index])
    if anomaly_type == "zero":
        physical.fill(0.0)
    elif anomaly_type == "gaussian":
        physical += rng.normal(0.0, 3.0 * scale, size=physical.shape).astype(np.float32)
    elif anomaly_type == "positive_bias":
        physical += 2.0 * scale
    else:
        physical -= 2.0 * scale

    changed = not np.array_equal(clean, physical)
    if normalized:
        physical = (physical - float(normalization_mean[channel_index])) / float(
            normalization_std[channel_index]
        )
    window[channel_index] = torch.as_tensor(
        physical,
        dtype=window.dtype,
        device=window.device,
    )
    return changed


def channel_flags(result: dict, evaluator: MaskedReconstructionEvaluator) -> np.ndarray:
    """Expand node gate decisions into configured target-channel order."""

    spec_by_name = {spec.name: spec for spec in evaluator.node_specs}
    flags = [
        bool(result["gated_node_flags"][node_name])
        for node_name in evaluator.target_node_names
        for _ in spec_by_name[node_name].channels
    ]
    if len(flags) != len(evaluator.target_channel_names):
        raise RuntimeError("Gate flags do not match the monitored channel order")
    return np.asarray(flags, dtype=bool)


def make_count_row(
    *,
    experiment: str,
    seed: int,
    anomaly_type: str,
    injected_sensor: str,
    reported_sensor: str,
    threshold_percentile: float,
    persistence: int,
    fault_windows: int,
    clean_windows: int,
    fault_alerts: int,
    clean_alerts: int,
    episodes: int = 0,
    detected_episodes: int = 0,
    skipped_windows: int = 0,
) -> dict:
    return {
        "experiment": experiment,
        "seed": int(seed),
        "anomaly_type": anomaly_type,
        "injected_sensor": injected_sensor,
        "reported_sensor": reported_sensor,
        "threshold_percentile": float(threshold_percentile),
        "persistence": int(persistence),
        "fault_windows": int(fault_windows),
        "clean_windows": int(clean_windows),
        "fault_alerts": int(fault_alerts),
        "clean_alerts": int(clean_alerts),
        "episodes": int(episodes),
        "detected_episodes": int(detected_episodes),
        "skipped_windows": int(skipped_windows),
    }


def _rate(numerator: int, denominator: int) -> float | None:
    return float(numerator / denominator) if denominator else None


def aggregate_seed_rows(rows: Sequence[dict]) -> list[dict]:
    """Aggregate counts and seed-level rates, including SD and a 95% CI."""

    keys = (
        "experiment",
        "anomaly_type",
        "injected_sensor",
        "reported_sensor",
        "threshold_percentile",
        "persistence",
    )
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)

    aggregated = []
    for key, group in sorted(grouped.items()):
        item = dict(zip(keys, key, strict=True))
        item["seed_count"] = len(group)
        for field in (
            "fault_windows",
            "clean_windows",
            "fault_alerts",
            "clean_alerts",
            "episodes",
            "detected_episodes",
            "skipped_windows",
        ):
            item[f"total_{field}"] = int(sum(row[field] for row in group))

        rate_specs = {
            "fault_alert_rate": ("fault_alerts", "fault_windows"),
            "false_alert_rate": ("clean_alerts", "clean_windows"),
            "episode_detection_rate": ("detected_episodes", "episodes"),
        }
        for name, (numerator, denominator) in rate_specs.items():
            item[f"pooled_{name}"] = _rate(
                item[f"total_{numerator}"], item[f"total_{denominator}"]
            )
            seed_rates = [
                value
                for row in group
                if (value := _rate(row[numerator], row[denominator])) is not None
            ]
            if seed_rates:
                values = np.asarray(seed_rates, dtype=np.float64)
                mean = float(values.mean())
                std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
                item[f"mean_{name}"] = mean
                item[f"std_{name}"] = std
                item[f"ci95_{name}"] = float(1.96 * std / math.sqrt(len(values)))
            else:
                item[f"mean_{name}"] = None
                item[f"std_{name}"] = None
                item[f"ci95_{name}"] = None
        aggregated.append(item)
    return aggregated


def save_json(path: str | Path, payload: object) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def wandb_table(wandb, rows: Sequence[dict]):
    if not rows:
        raise ValueError("Cannot create an empty W&B table")
    columns = list(rows[0])
    return wandb.Table(
        columns=columns,
        data=[[row.get(column) for column in columns] for row in rows],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, help="Optional matching TOML; defaults to the checkpoint's recorded TOML"
    )
    parser.add_argument("--stats", type=Path, default=DEFAULT_STATS)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--num-samples", type=int, default=DEFAULT_NUM_SAMPLES)
    parser.add_argument("--episodes-per-file", type=int, default=5)
    parser.add_argument(
        "--threshold-percentiles",
        nargs="+",
        type=float,
        default=list(DEFAULT_THRESHOLD_PERCENTILES),
    )
    parser.add_argument(
        "--experiment",
        choices=("both", "window", "persistence"),
        default="persistence",
    )
    parser.add_argument(
        "--wandb-mode", choices=("online", "offline", "disabled"), default="online"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("--seeds must be unique")
    if args.num_samples < 2:
        raise ValueError("--num-samples must be at least 2")
    threshold_percentiles = tuple(float(value) for value in args.threshold_percentiles)
    if len(set(threshold_percentiles)) != len(threshold_percentiles):
        raise ValueError("--threshold-percentiles must be unique")
    if any(value < 0.0 or value > 100.0 for value in threshold_percentiles):
        raise ValueError("--threshold-percentiles must be between 0 and 100")

    output_dir = args.output_dir or (
        DEFAULT_OUTPUT_ROOT / args.checkpoint.resolve().parent.name
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    import wandb

    configure_wandb_local_dirs(output_dir)
    run = wandb.init(
        project=WANDB_PROJECT,
        name=args.checkpoint.resolve().parent.name,
        mode=args.wandb_mode,
        dir=str(output_dir.resolve()),
        config={
            "checkpoint": str(args.checkpoint.resolve()),
            "validation_statistics": str(args.stats.resolve()),
            "threshold_percentiles": list(threshold_percentiles),
            "num_samples": args.num_samples,
            "seeds": list(args.seeds),
            "anomaly_types": list(ANOMALY_TYPES),
            "episodes_per_file": args.episodes_per_file,
        },
    )

    def update_progress(stage: str, completed: int, total: int) -> None:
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

    try:
        update_progress("loading_model", 0, 1)
        evaluator = MaskedReconstructionEvaluator(
            config_path=args.config,
            checkpoint_path=args.checkpoint,
            device=args.device,
        )
        run.config.update({"config": str(evaluator.config_path)})
        if not evaluator.config.contemporaneous:
            raise ValueError("RQ2 must use the structured graph (contemporaneous=true)")
        regime_std = load_regime_std(args.stats, evaluator.channels)
        update_progress("loading_model", 1, 1)

        percentile_text = ", ".join(f"{value:g}" for value in threshold_percentiles)
        print(f"Calibrating validation gate thresholds at {percentile_text} percent ...")
        update_progress("calibrating_validation", 0, 1)
        calibrations = evaluator.calibrate_validation_thresholds(
            percentile=threshold_percentiles,
            num_samples=args.num_samples,
            batch_size=evaluator.config.streaming_evaluation_batch_size,
            interval_levels=evaluator.config.streaming_evaluation_interval_levels,
        )
        save_json(output_dir / "calibrations.json", calibrations)
        for percentile_label, calibration in calibrations.items():
            save_json(
                output_dir / f"calibration_{percentile_label}.json", calibration
            )
        update_progress("calibrating_validation", 1, 1)

        window_result = None
        persistence_result = None
        if args.experiment in {"both", "window"}:
            from RQ2.window_level_anomalies import run_window_experiment

            window_seed_rows = []
            window_schedules = None
            total_runs = len(calibrations) * len(args.seeds)
            for threshold_index, (percentile_label, calibration) in enumerate(
                calibrations.items()
            ):
                progress_offset = threshold_index * len(args.seeds)
                result = run_window_experiment(
                    evaluator=evaluator,
                    regime_std=regime_std,
                    thresholds=calibration["window_gate_thresholds"],
                    threshold_percentile=calibration["percentile"],
                    seeds=args.seeds,
                    num_samples=args.num_samples,
                    progress_callback=lambda completed, _, offset=progress_offset,
                    label=percentile_label: (
                        update_progress(
                            f"window_anomalies_p{label}",
                            offset + completed,
                            total_runs,
                        )
                    ),
                )
                window_seed_rows.extend(result["seed_rows"])
                if window_schedules is None:
                    window_schedules = result["schedules"]
                elif window_schedules != result["schedules"]:
                    raise RuntimeError("Window schedules changed across thresholds")
            window_result = {
                "seed_rows": window_seed_rows,
                "aggregate_rows": aggregate_seed_rows(window_seed_rows),
                "schedules": window_schedules,
            }
            save_json(
                output_dir / "window_seed_rows.json", window_result["seed_rows"]
            )
            save_json(
                output_dir / "window_aggregate.json", window_result["aggregate_rows"]
            )
            save_json(
                output_dir / "window_schedules.json", window_result["schedules"]
            )

        if args.experiment in {"both", "persistence"}:
            from RQ2.persistent_anomalies import run_persistence_experiment

            persistence_seed_rows = []
            persistence_schedules = None
            total_runs = len(calibrations) * len(args.seeds)
            for threshold_index, (percentile_label, calibration) in enumerate(
                calibrations.items()
            ):
                progress_offset = threshold_index * len(args.seeds)
                result = run_persistence_experiment(
                    evaluator=evaluator,
                    regime_std=regime_std,
                    thresholds=calibration["window_gate_thresholds"],
                    threshold_percentile=calibration["percentile"],
                    seeds=args.seeds,
                    num_samples=args.num_samples,
                    episodes_per_file=args.episodes_per_file,
                    progress_callback=lambda completed, _, offset=progress_offset,
                    label=percentile_label: (
                        update_progress(
                            f"persistence_anomalies_p{label}",
                            offset + completed,
                            total_runs,
                        )
                    ),
                )
                persistence_seed_rows.extend(result["seed_rows"])
                if persistence_schedules is None:
                    persistence_schedules = result["schedules"]
                elif persistence_schedules != result["schedules"]:
                    raise RuntimeError(
                        "Persistence schedules changed across thresholds"
                    )
            persistence_result = {
                "seed_rows": persistence_seed_rows,
                "aggregate_rows": aggregate_seed_rows(persistence_seed_rows),
                "schedules": persistence_schedules,
            }
            save_json(
                output_dir / "persistence_seed_rows.json",
                persistence_result["seed_rows"],
            )
            save_json(
                output_dir / "persistence_aggregate.json",
                persistence_result["aggregate_rows"],
            )
            save_json(
                output_dir / "persistence_schedules.json",
                persistence_result["schedules"],
            )

        update_progress("uploading_results", 0, 1)
        if window_result is not None:
            run.log(
                {
                    "window_anomaly_results": wandb_table(
                        wandb, window_result["aggregate_rows"]
                    )
                }
            )
        if persistence_result is not None:
            run.log(
                {
                    "persistence_anomaly_results": wandb_table(
                        wandb, persistence_result["aggregate_rows"]
                    )
                }
            )
        update_progress("complete", 1, 1)
    finally:
        run.finish()

    print(f"Saved RQ2 results to {output_dir}")


if __name__ == "__main__":
    main()
