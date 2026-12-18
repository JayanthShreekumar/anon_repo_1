"""Evaluate the trained DAMADICS model on the four real fault-day recordings."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from RQ2.common import (
    DEFAULT_NUM_SAMPLES, DEFAULT_SEEDS, DEFAULT_THRESHOLD_PERCENTILES,
    aggregate_seed_rows, wandb_table,
)
from RQ2.persistent_anomalies import PERSISTENCE_WINDOWS
from utils.training import config_to_jsonable, configure_wandb_local_dirs, make_run_dir, write_json

from .anomaly import (
    FAULT_TYPES, REPORTS, TRUTH_NAMES, calibrate, count_file, evaluate_file,
    load_anomaly_evaluator, paper_table, pool_files, window_truth,
)
from .data import ROOT, fault_events


DEFAULT_CHECKPOINT = ROOT / "outputs/rq5/rq5_damadics_20261111_143125/checkpoint_best_streaming_crps.pt"


def write_csv(path, rows):
    assert rows, f"No rows for {path}"
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def progress(run, stage, completed, total):
    if run is not None:
        run.summary["progress_stage"] = stage
        run.summary["progress_completed"] = completed
        run.summary["progress_total"] = total
        run.log({"progress/completed": completed, "progress/total": total,
                 "progress/fraction": completed / total})


def save_rollout(directory, dataset, truth, flags, alerts, true_labels, trace, thresholds, seed,
                 initialization_windows=1):
    """Save first-seed trajectories and all window decisions in original units."""
    from matplotlib import pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    starts = dataset.window_starts
    end_times = dataset.elapsed_sec[starts + dataset.window_samples - 1]
    arrays = {
        **trace, "target_names": np.asarray(("X", "F")), "seed": seed,
        "initialization_windows": initialization_windows,
        "scored_window_mask": np.arange(len(dataset)) >= initialization_windows,
        "window_start_s": dataset.elapsed_sec[starts], "window_end_s": end_times,
        "potential_fault_label": truth["label"], "gate_flags": flags,
        "fault_types": np.asarray(FAULT_TYPES),
        "potential_fault_type_flags": np.column_stack([truth["by_type"][name] for name in FAULT_TYPES]),
        "ground_truth_names": np.asarray(TRUTH_NAMES),
        **{f"true_fault_labels_rho{required}": values for required, values in true_labels.items()},
        **{f"persistent_flags_rho{required}": values for required, values in alerts.items()},
        "persistent_report_names": np.asarray(REPORTS),
    }
    np.savez_compressed(directory / f"{dataset.file_path.stem}.npz", **arrays)
    rows = []
    for index, channel in enumerate(("X", "F")):
        fig, axes = plt.subplots(2, 1, figsize=(16, 6), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1]}, layout="constrained")
        axes[0].plot(trace["time_sec"], trace["actual"][:, index], color="black", lw=0.7, label="Ground truth")
        axes[0].plot(trace["time_sec"], trace["median"][:, index], color="#2e6fba", lw=0.7, label="Predictive median")
        axes[0].fill_between(trace["time_sec"], trace["lower_90"][:, index], trace["upper_90"][:, index],
                             color="#2e6fba", alpha=0.15, label="90% interval")
        axes[0].set_ylabel(f"{channel} (original units)")
        axes[1].plot(end_times, trace["window_gate_scores"][:, index], color="#2e6fba", lw=0.8)
        axes[1].axhline(thresholds[channel], color="#c44e52", ls="--", label="Gate threshold")
        axes[1].set_ylabel("Normalized CRPS")
        axes[1].set_xlabel("Seconds from midnight")
        initialization_end = dataset.elapsed_sec[starts[initialization_windows - 1]] + (
            dataset.window_samples / dataset.sample_rate_hz
        )
        for axis in axes:
            axis.axvspan(dataset.elapsed_sec[starts[0]], initialization_end,
                         color="gray", alpha=0.15, label="Observation-informed initialization")
            for event in truth["events"]:
                axis.axvspan(event["start"], event["end"], color="#c44e52", alpha=0.15)
            axis.legend(loc="upper right", fontsize=8)
            axis.grid(alpha=0.2)
        fig.suptitle(f"Actuator 1 | {dataset.file_path.name} | {channel} | gated rollout | seed {seed}\n"
                     "Shaded red intervals: documented actuator faults")
        path = directory / f"{dataset.file_path.stem}_{channel}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        rows.append({"file": dataset.file_path.name, "node": channel, "seed": seed, "plot": str(path)})
    return rows


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device")
    parser.add_argument("--num-samples", type=int, default=DEFAULT_NUM_SAMPLES)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--threshold-percentiles", type=float, nargs="+", default=list(DEFAULT_THRESHOLD_PERCENTILES))
    parser.add_argument("--persistence-windows", type=int, nargs="+", default=list(PERSISTENCE_WINDOWS))
    parser.add_argument("--initialization-windows", type=int, default=1,
                        help="Accept observation-informed states without gating/scoring for this many initial windows")
    parser.add_argument("--exclude-files", nargs="+", default=[], help="Reserved fault-day filenames to omit from evaluation")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--wandb-project", default="rq5_damadics_anomaly")
    parser.add_argument("--wandb-mode", choices=("online", "offline"), default="online")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--max-windows", type=int, default=0, help="Debug only: cap windows per file, including calibration; 0 uses full days")
    return parser.parse_args()


def main():
    args = parse_args()
    assert args.num_samples >= 2
    assert len(set(args.seeds)) == len(args.seeds)
    assert len(set(args.threshold_percentiles)) == len(args.threshold_percentiles)
    assert all(np.isfinite(p) and 0 <= p <= 100 for p in args.threshold_percentiles)
    assert len(set(args.persistence_windows)) == len(args.persistence_windows)
    assert all(value >= 1 for value in args.persistence_windows)
    assert args.initialization_windows >= 1
    assert len(set(args.exclude_files)) == len(args.exclude_files), "Duplicate excluded filenames"
    assert args.max_windows == 0 or args.max_windows >= 2
    evaluator, checkpoint = load_anomaly_evaluator(args.checkpoint, args.device)
    config = evaluator.config
    all_paths = sorted(evaluator.datasets["anomaly"].files)
    excluded = set(args.exclude_files)
    assert excluded <= {path.name for path in all_paths}, f"Unknown excluded files: {excluded}"
    # Keep original indices: excluding a file must not change another file's MC seed.
    paths = [(index, path) for index, path in enumerate(all_paths) if path.name not in excluded]
    assert paths, "No fault-day files selected"
    for _, path in paths:
        assert args.initialization_windows < len(evaluator.datasets["anomaly"].file_stream(path, args.max_windows)), (
            f"Initialization leaves no scored windows: {path.name}"
        )
    dates = {datetime.strptime(path.name, "%d%m%Y.txt").date().isoformat() for _, path in paths}
    directory = (args.output_dir or make_run_dir(ROOT / "outputs/rq5_anomaly", args.checkpoint.parent.name)).resolve()
    assert directory.is_relative_to(ROOT / "outputs"), "Artifacts must stay under outputs/"
    directory.mkdir(parents=True, exist_ok=False)
    metadata = {
        "checkpoint": str(args.checkpoint.resolve()), "selected_epoch": checkpoint["epoch"],
        "training_config": config_to_jsonable(config), "graph_config": checkpoint["graph_config"],
        "normalization": checkpoint["normalization"], "split_files": checkpoint["split_files"],
        "fault_events": [event for event in fault_events() if event["actuator"] == 1 and event["date"] in dates],
        "evaluated_files": [path.name for _, path in paths], "excluded_files": sorted(excluded),
        "threshold_percentiles": args.threshold_percentiles, "persistence_windows": args.persistence_windows,
        "num_samples": args.num_samples, "seeds": args.seeds, "fault_types": list(FAULT_TYPES),
        "initialization_windows": args.initialization_windows,
        "initialization_duration_seconds": config.window_seconds + (args.initialization_windows - 1) * config.stride_seconds,
        "initialization_policy": "observation_informed_posterior_without_gating_or_scoring",
        "first_scored_window_index": args.initialization_windows,
        "sampling_alignment": "normal_per_node_prior_noise_draws_consumed_during_initialization",
        "potential_ground_truth_rule": "any_sample_in_full_window_overlaps_actuator_fault_interval_[start,end)",
        "ground_truth_rule": "rho_consecutive_potential_anomalies; only_the_threshold_reaching_suffix_is_positive",
        "persistence_applies_to": "ground_truth_and_predictions", "actuator_alarm": "OR_after_per_node_persistence",
        "negative_windows": "no_persistent_actuator_1_fault_at_requested_rho; includes_nonpersistent_fault_prefixes",
        "clean_control": "ground_truth_negative_windows_within_evaluated_fault_day_recordings",
        "episode_eligibility": "at_least_one_window_reaches_requested_ground_truth_persistence",
        "max_windows": args.max_windows, "partial_evaluation": args.max_windows > 0,
        "plot_seed": args.seeds[0], "wandb_project": args.wandb_project, "wandb_mode": args.wandb_mode,
    }
    write_json(directory / "config.json", metadata)
    print(f"Checkpoint: {args.checkpoint} (epoch {checkpoint['epoch']})\nOutput: {directory}\n"
          f"Initialization: {args.initialization_windows} observation-informed windows; "
          f"first scored window index: {args.initialization_windows}", flush=True)
    context = nullcontext(None)
    if not args.no_wandb:
        import wandb
        configure_wandb_local_dirs(directory)
        context = wandb.init(project=args.wandb_project, entity=config.wandb_entity or None,
                             name=directory.name, mode=args.wandb_mode, dir=str(directory),
                             config=metadata, tags=["rq5", "damadics", "rq2"])
    with context as run:
        progress(run, "calibrating_validation", 0, 1)
        calibrations = calibrate(evaluator, args.threshold_percentiles, args.num_samples, args.max_windows)
        write_json(directory / "calibrations.json", calibrations)
        progress(run, "calibrating_validation", 1, 1)
        file_rows, episode_rows = [], []
        completed = 0
        total = len(calibrations) * len(args.seeds) * len(paths)
        for label, calibration in calibrations.items():
            evaluator.validate_calibration(calibration, args.num_samples, calibration["percentile"])
            write_json(directory / f"calibration_{label}.json", calibration)
            plot_rows = []
            for seed in args.seeds:
                for index, path in paths:
                    print(f"p{label}, seed {seed}, {path.name}", flush=True)
                    dataset = evaluator.datasets["anomaly"].file_stream(path, args.max_windows)
                    truth = window_truth(dataset)
                    traces = not args.no_plots and seed == args.seeds[0]
                    flags, trace = evaluate_file(evaluator, dataset, calibration["window_gate_thresholds"],
                                                 seed, index, args.num_samples, traces, args.initialization_windows)
                    rows, episodes, alerts, true_labels = count_file(
                        dataset, truth, flags, seed, calibration["percentile"], args.persistence_windows,
                        args.initialization_windows,
                    )
                    file_rows.extend(rows)
                    episode_rows.extend(episodes)
                    decisions = directory / "window_decisions" / f"p{label}" / f"seed{seed}"
                    decisions.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(decisions / f"{path.stem}.npz", window_starts=dataset.window_starts,
                                        initialization_windows=args.initialization_windows,
                                        scored_window_mask=np.arange(len(dataset)) >= args.initialization_windows,
                                        potential_fault_label=truth["label"], gate_flags=flags,
                                        ground_truth_names=np.asarray(TRUTH_NAMES),
                                        **{f"true_fault_labels_rho{rho}": values for rho, values in true_labels.items()},
                                        report_names=np.asarray(REPORTS),
                                        **{f"persistent_flags_rho{rho}": values for rho, values in alerts.items()})
                    if traces:
                        plot_rows.extend(save_rollout(directory / "plots" / f"p{label}", dataset, truth, flags,
                                                      alerts, true_labels, trace, calibration["window_gate_thresholds"], seed,
                                                      args.initialization_windows))
                    completed += 1
                    progress(run, f"persistence_anomalies_p{label}", completed, total)
            if run is not None and plot_rows:
                for channel in ("X", "F"):
                    run.log({f"01_streaming/anomaly_{channel}_gated_reconstruction_files_p{label}": wandb.Table(
                        columns=["file", "seed", "threshold_percentile", "reconstruction_plot"],
                        data=[[row["file"], row["seed"], calibration["percentile"], wandb.Image(row["plot"])]
                              for row in plot_rows if row["node"] == channel],
                    )})
            # Persist each completed percentile; a later interruption loses no finished tables.
            seed_rows = pool_files(file_rows)
            aggregate = aggregate_seed_rows(seed_rows)
            write_json(directory / "persistence_seed_rows.json", seed_rows)
            write_json(directory / "persistence_aggregate.json", aggregate)
        table = paper_table(aggregate, args.threshold_percentiles, args.persistence_windows)
        write_csv(directory / "paper_table.csv", table)
        write_csv(directory / "per_file_metrics.csv", file_rows)
        write_json(directory / "episode_detections.json", episode_rows)
        if episode_rows:
            write_csv(directory / "episode_detections.csv", episode_rows)
        if run is not None:
            run.log({"persistence_anomaly_results": wandb_table(wandb, aggregate),
                     "paper_table": wandb_table(wandb, table),
                     "per_file_anomaly_results": wandb_table(wandb, file_rows)})
            if episode_rows:
                run.log({"episode_detections": wandb_table(wandb, episode_rows)})
            for row in aggregate:
                prefix = f"p{row['threshold_percentile']:g}/rho{row['persistence']}/{row['reported_sensor']}/{row['anomaly_type']}"
                for name in ("fault_alert_rate", "false_alert_rate", "episode_detection_rate"):
                    run.summary[f"{prefix}/{name}"] = row[f"pooled_{name}"]
        progress(run, "complete", 1, 1)
    print(f"Saved DAMADICS anomaly results to {directory}", flush=True)


if __name__ == "__main__":
    main()
