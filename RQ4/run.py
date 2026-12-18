"""Repeat RQ2's persistent-anomaly table under gate, no-gate and oracle-gate policies."""

import argparse
from contextlib import nullcontext
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from main import load_toml_config
from RQ4 import REPO_ROOT
from RQ4.gating import POLICIES, PolicyEvaluator, paper_table
from RQ2.common import (
    ANOMALY_TYPES, DEFAULT_NUM_SAMPLES, DEFAULT_SEEDS, DEFAULT_STATS,
    aggregate_seed_rows, load_regime_std, wandb_table,
)
from RQ2.persistent_anomalies import PERSISTENCE_WINDOWS, run_persistence_experiment
from utils.training import config_to_jsonable, configure_wandb_local_dirs


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Optional matching training TOML; otherwise use the checkpoint's recorded TOML")
    parser.add_argument("--device", help="Override checkpoint device")
    parser.add_argument("--stats", type=Path, default=DEFAULT_STATS)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--episodes-per-file", type=int, default=5)
    parser.add_argument("--num-samples", type=int, default=DEFAULT_NUM_SAMPLES)
    parser.add_argument("--threshold-percentiles", type=float, nargs="+", default=[95.0, 99.0])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wandb-project", default="rq4_wr_icm_flow_new_graph")
    parser.add_argument("--wandb-entity", default="")
    args = parser.parse_args(argv)
    assert args.episodes_per_file >= 1 and args.num_samples >= 2
    assert len(set(args.seeds)) == len(args.seeds), "Seeds must be unique"
    assert len(set(args.threshold_percentiles)) == len(args.threshold_percentiles)
    assert all(np.isfinite(value) and 0 <= value <= 100 for value in args.threshold_percentiles)

    checkpoint = args.checkpoint.resolve()
    evaluator = PolicyEvaluator(checkpoint, args.config, args.device)
    config = evaluator.config
    assert config.contemporaneous, "RQ4 must use the same structured graph as RQ2"
    source = json.loads(args.stats.read_text())["source"]
    assert source["sample_rate_hz"] == config.sample_rate_hz, "Corruption statistics have a different Hz"
    for key in ("data_dir", "boundaries_csv"):
        assert Path(source[key]).resolve() == getattr(config, key).resolve(), f"Corruption statistics mismatch: {key}"
    validation_ids = {path.stem for path in (config.data_dir / "val").glob("*.txt")}
    assert set(source["run_ids"]) == validation_ids, "Corruption statistics use different validation files"
    regime_std = load_regime_std(args.stats, evaluator.channels)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    directory = (args.output_dir or REPO_ROOT / "outputs" / "rq4" / f"{checkpoint.parent.name}_{timestamp}").resolve()
    assert directory.is_relative_to(REPO_ROOT / "outputs"), "Artifacts must stay under outputs/"
    directory.mkdir(parents=True, exist_ok=False)
    metadata = dict(
        checkpoint=str(checkpoint), training_config=config_to_jsonable(config),
        graph_config=load_toml_config(evaluator.config_path), corruption_statistics=str(args.stats.resolve()),
        policies=list(POLICIES), anomaly_types=list(ANOMALY_TYPES), seeds=args.seeds,
        episodes_per_file=args.episodes_per_file, num_samples=args.num_samples,
        threshold_percentiles=args.threshold_percentiles, persistence_windows=list(PERSISTENCE_WINDOWS),
        protocol="RQ2.persistent_anomalies.run_persistence_experiment",
    )
    write_json(directory / "config.json", metadata)
    context = nullcontext(None)
    if args.wandb:
        import wandb
        configure_wandb_local_dirs(directory)
        context = wandb.init(
            project=args.wandb_project, entity=args.wandb_entity or None,
            mode="online", name=directory.name, dir=str(directory), config=metadata,
            tags=["rq4", "gate-ablation"],
        )
    with context as run:
        print("Calibrating the same validation thresholds as RQ2 ...", flush=True)
        calibrations = evaluator.calibrate_validation_thresholds(
            percentile=tuple(args.threshold_percentiles), num_samples=args.num_samples,
            batch_size=config.streaming_evaluation_batch_size,
            interval_levels=config.streaming_evaluation_interval_levels,
        )
        write_json(directory / "calibrations.json", calibrations)
        schedules = None
        for policy in POLICIES:
            evaluator.policy = policy
            seed_rows = []
            for calibration in calibrations.values():
                print(f"Running RQ2 protocol: {policy}, percentile {calibration['percentile']:g}", flush=True)
                result = run_persistence_experiment(
                    evaluator=evaluator, regime_std=regime_std,
                    thresholds=calibration["window_gate_thresholds"], threshold_percentile=calibration["percentile"],
                    seeds=args.seeds, num_samples=args.num_samples, episodes_per_file=args.episodes_per_file,
                )
                if schedules is None:
                    schedules = result["schedules"]
                    write_json(directory / "persistence_schedules.json", schedules)
                assert result["schedules"] == schedules, "Fault schedules changed across policies or thresholds"
                seed_rows.extend(result["seed_rows"])
            aggregate_rows = aggregate_seed_rows(seed_rows)
            policy_directory = directory / policy
            policy_directory.mkdir()
            write_json(policy_directory / "persistence_seed_rows.json", seed_rows)
            write_json(policy_directory / "persistence_aggregate.json", aggregate_rows)
            rows = paper_table(evaluator, aggregate_rows, args.threshold_percentiles)
            with (policy_directory / "paper_table.csv").open("x", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            if run is not None:
                run.log({
                    f"{policy}/paper_table": wandb_table(wandb, rows),
                    f"{policy}/persistence_anomaly_results": wandb_table(wandb, aggregate_rows),
                })
            print(f"Saved {policy}: {policy_directory}", flush=True)
    print(f"Saved RQ4 tables: {directory}", flush=True)


if __name__ == "__main__":
    main()
