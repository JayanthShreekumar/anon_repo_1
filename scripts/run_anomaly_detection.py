#!/usr/bin/env python3
"""Run clean and single-sensor fault rollouts over every test file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.masked_reconstruction_eval import MaskedReconstructionEvaluator
from utils.streaming_evaluation import evaluate_gated_rollout_split
from utils.training import configure_wandb_local_dirs


FAULTS = ("zero", "random")
THRESHOLD_PERCENTILES = (95.0, 99.0, 99.5)
PERSISTENCE_WINDOWS = (2, 5, 10)
DEFAULT_NUM_SAMPLES = 100
WANDB_PROJECT = "ICRA_2027_anomaly_detection_AD"


class FaultInjectedEvaluator:
    """Delegate to an evaluator after corrupting one physical sensor array."""

    def __init__(self, evaluator, channel: str, fault: str, seed: int) -> None:
        self.evaluator = evaluator
        self.channel = channel
        self.fault = fault
        self.rng = np.random.default_rng(seed)

    def __getattr__(self, name):
        return getattr(self.evaluator, name)

    def make_streaming_dataset(self, file_path, streaming_stride_samples):
        dataset = self.evaluator.make_streaming_dataset(
            file_path=file_path,
            streaming_stride_samples=streaming_stride_samples,
        )
        channel_index = dataset.channels.index(self.channel)
        if self.fault == "zero":
            dataset.raw_x[:, channel_index] = 0.0
        else:
            dataset.raw_x[:, channel_index] = self.rng.permutation(
                dataset.raw_x[:, channel_index]
            )
        return dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        help="Optional matching TOML; defaults to the checkpoint's recorded TOML",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-samples", type=int, default=DEFAULT_NUM_SAMPLES)
    parser.add_argument("--random-seed", type=int, default=None)
    parser.add_argument(
        "--wandb-mode",
        choices=("online", "offline", "disabled"),
        default="online",
    )
    return parser.parse_args()


def rollout(
    evaluator,
    calibration: dict,
    threshold_percentile: float,
    num_samples: int,
) -> dict[str, dict]:
    result = evaluate_gated_rollout_split(
        evaluator=evaluator,
        split="test",
        window_gate_thresholds=calibration["window_gate_thresholds"],
        threshold_percentile=threshold_percentile,
        persistence_windows=PERSISTENCE_WINDOWS,
        num_samples=num_samples,
        interval_levels=evaluator.config.streaming_evaluation_interval_levels,
        seed_offset=10_000,
    )
    return result["anomaly_flag_counts"]


def flag_column(
    percentile: float,
    persistence: int,
    node: str,
) -> str:
    return f"{percentile:g}_{persistence}_{node}"


def main() -> None:
    args = parse_args()
    import wandb

    run_name = args.checkpoint.resolve().parent.name
    configure_wandb_local_dirs(args.checkpoint.resolve().parent)
    run = wandb.init(
        project=WANDB_PROJECT,
        name=run_name,
        mode=args.wandb_mode,
        dir=str(args.checkpoint.resolve().parent),
        config={
            "checkpoint": str(args.checkpoint.resolve()),
            "threshold_percentiles": list(THRESHOLD_PERCENTILES),
            "persistence_windows": list(PERSISTENCE_WINDOWS),
            "num_samples": args.num_samples,
            "random_fault": "permutation of the clean sensor samples",
        },
    )
    try:
        evaluator = MaskedReconstructionEvaluator(
            config_path=args.config,
            checkpoint_path=args.checkpoint,
            device=args.device,
        )
        spec_by_name = {spec.name: spec for spec in evaluator.node_specs}
        targets = tuple(
            (name, channel) for name in evaluator.target_node_names
            for channel in spec_by_name[name].channels
        )

        config = evaluator.config
        test_files = sorted((config.data_dir / "test").glob("*.txt"))
        if not test_files:
            raise FileNotFoundError(
                f"No test files found in {config.data_dir / 'test'}"
            )
        random_seed = config.seed if args.random_seed is None else args.random_seed
        run.config.update(
            {
                "test_files": [path.name for path in test_files],
                "random_seed": random_seed,
                "config": str(evaluator.config_path),
            }
        )

        print(
            f"Calibrating thresholds {THRESHOLD_PERCENTILES} with "
            f"{args.num_samples} samples ..."
        )
        calibrations = evaluator.calibrate_validation_thresholds(
            percentile=THRESHOLD_PERCENTILES,
            num_samples=args.num_samples,
            batch_size=config.streaming_evaluation_batch_size,
            interval_levels=config.streaming_evaluation_interval_levels,
        )

        print(f"Running {len(test_files)} test files")
        clean_counts = {}
        for percentile in THRESHOLD_PERCENTILES:
            label = f"{percentile:g}"
            print(f"Running clean baseline / p{label} ...")
            clean_counts[label] = rollout(
                evaluator,
                calibrations[label],
                percentile,
                args.num_samples,
            )

        clean_row = {
            "fault_node": "none",
            "fault_sensor": "none",
            "fault_type": "clean",
        }
        for percentile in THRESHOLD_PERCENTILES:
            for persistence in PERSISTENCE_WINDOWS:
                by_target = clean_counts[f"{percentile:g}"][str(persistence)][
                    "by_target"
                ]
                for node, channel in targets:
                    clean_row[flag_column(percentile, persistence, node)] = (
                        by_target[channel]
                    )

        rows = [clean_row]
        for target_index, (fault_node, fault_channel) in enumerate(targets):
            for fault in FAULTS:
                row = {
                    "fault_node": fault_node,
                    "fault_sensor": fault_channel,
                    "fault_type": fault,
                }
                for percentile in THRESHOLD_PERCENTILES:
                    label = f"{percentile:g}"
                    print(f"Running {fault_channel} / {fault} / p{label} ...")
                    fault_evaluator = FaultInjectedEvaluator(
                        evaluator=evaluator,
                        channel=fault_channel,
                        fault=fault,
                        seed=random_seed + target_index,
                    )
                    counts = rollout(
                        fault_evaluator,
                        calibrations[label],
                        percentile,
                        args.num_samples,
                    )
                    for persistence in PERSISTENCE_WINDOWS:
                        by_target = counts[str(persistence)]["by_target"]
                        for node, channel in targets:
                            row[flag_column(percentile, persistence, node)] = (
                                by_target[channel]
                            )
                rows.append(row)

        print("Clean flags:", clean_counts)
        for row in rows:
            print(row)

        table_columns = [
            "fault_node",
            "fault_sensor",
            "fault_type",
            *[
                flag_column(percentile, persistence, node)
                for percentile in THRESHOLD_PERCENTILES
                for persistence in PERSISTENCE_WINDOWS
                for node, _ in targets
            ],
        ]
        table = wandb.Table(
            columns=table_columns,
            data=[[row[column] for column in table_columns] for row in rows],
        )
        run.log({"fault_flag_counts": table})
    finally:
        run.finish()


if __name__ == "__main__":
    main()
