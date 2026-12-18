"""Nominal validation calibration and graph-ordered gate/no-gate evaluation."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from moirai.config import checkpoint_digest, output_path, write_json
from moirai.data import prediction_batches, streaming_datasets
from moirai.model import load_checkpoint
from moirai.wandb_logging import log_evaluation
from utils.anomaly_persistence import consecutive_persistence
from utils.masked_reconstruction_eval import PREDICTIVE_SCALE_FLOOR_FRACTION


def validation_standardized_crps(model, datasets, config):
    """Average physical CRPS divided by each channel's train-only std.

    This checkpoint criterion gives channels equal weight despite differing
    physical units. It differs from the anomaly score's predictive-std divisor.
    """

    model.eval()
    total, count = 0.0, 0
    for index, dataset in enumerate(datasets):
        # Reuse the same MC random stream each epoch so validation changes reflect
        # model updates instead of a fresh, unrelated set of predictive draws.
        torch.manual_seed(config.seed + index)
        for _, result in prediction_batches(model, dataset, config, batch_size=config.batch_size):
            total += (result["crps"] / model.channel_std[model.output_indices][None, :, None]).sum().item()
            count += result["crps"].numel()
    assert count > 0
    return total / count


def calibration_metadata(checkpoint: Path, config):
    """Describe every setting that determines the calibrated score distribution."""

    # Format 2 records PIC-VAE's exact floor clamp order; old format-1 thresholds
    # must be recalculated. The weight/config digest also rejects stale thresholds
    # even if a checkpoint directory is reused or its contents are modified.
    return {
        "format_version": 2, "checkpoint_sha256": checkpoint_digest(checkpoint),
        "training_config": asdict(config), "num_samples": config.num_samples,
        "context": "teacher_forced_graph_restricted_previous_window",
        "statistic": "per_channel_window_median_scale_normalized_crps",
        "normalization": "mc_predictive_population_std",
        "scale_floor_fraction": PREDICTIVE_SCALE_FLOOR_FRACTION,
        "scale_floor_rule": "clamp_train_std_to_dtype_epsilon_then_multiply_by_fraction",
    }


def calibrate(model, datasets, config, checkpoint):
    """Estimate per-channel window-score percentiles on nominal validation files."""

    values = []
    for index, dataset in enumerate(datasets):
        torch.manual_seed(config.seed + index)
        # Defaults keep gating off: each prediction uses measured parents and
        # preceding measurements. No predictive replacement is carried into the
        # next calibration window, even for an unusually high-scoring sample.
        for _, result in prediction_batches(model, dataset, config, batch_size=config.batch_size):
            values.append(result["scores"].cpu())
    scores = torch.cat(values)
    # Pool whole-file validation windows, not oversampled training chunks.
    thresholds = torch.quantile(scores, config.threshold_percentile / 100, dim=0)
    assert torch.isfinite(thresholds).all()
    return {
        **calibration_metadata(checkpoint, config),
        "threshold_percentile": config.threshold_percentile,
        "thresholds": dict(zip(model.target_channels, thresholds.tolist())),
        "validation_windows": len(scores),
        "validation_files": [str(dataset.file_path.resolve()) for dataset in datasets],
    }


def load_thresholds(path, model, config, checkpoint):
    """Require thresholds calibrated for these exact weights and score settings."""

    calibration = json.loads(Path(path).read_text())
    for key, value in calibration_metadata(checkpoint, config).items():
        assert calibration[key] == value, f"Calibration mismatch: {key}"
    assert calibration["threshold_percentile"] == config.threshold_percentile
    assert set(calibration["thresholds"]) == set(model.target_channels)
    values = torch.tensor([calibration["thresholds"][c] for c in model.target_channels], device=model.device)
    assert torch.isfinite(values).all() and (values >= 0).all()
    return values


def evaluate_file(model, dataset, config, thresholds, gate, persistence):
    """Return original observations, predictions, and decisions for one file.

    Physical traces have shape [scored_samples, target_channels]. Scores, gate
    flags, and persistence outputs have shape [scored_windows, target_channels].
    The first measured window initializes history and appears in neither array.
    """

    collected = {key: [] for key in (
        "time_sec", "sample_indices", "observed", "mean", "median", "lower50", "upper50", "lower90", "upper90",
        "crps", "normalized_crps", "scores", "raw_flags", "gate_applied",
    )}
    for batch, result in prediction_batches(
        # Both modes use one window per batch to match their sampling schedule
        # until a gate decision changes the conditioning history/context.
        model, dataset, config, thresholds=thresholds, gate=gate, batch_size=1,
    ):
        collected["time_sec"].append(batch["time_sec"].numpy().reshape(-1))
        collected["sample_indices"].append(batch["sample_indices"].numpy().reshape(-1))
        # Always score/store the original observations, even if the model's
        # selected context used an imputed predictive mean for this window.
        observed = batch["x"][:, model.output_indices]
        if config.normalize:
            observed = observed * model.channel_std.cpu()[model.output_indices][None, :, None] + model.channel_mean.cpu()[model.output_indices][None, :, None]
        collected["observed"].append(observed.transpose(1, 2).reshape(-1, len(model.target_channels)).numpy())
        for key in result.keys() - {"selected"}:
            value = result[key].cpu()
            if value.ndim == 3:
                # [windows, channels, within_window_time] -> [samples, channels].
                value = value.transpose(1, 2).reshape(-1, len(model.target_channels))
            collected[key].append(value.numpy())
    trace = {key: np.concatenate(values) for key, values in collected.items()}
    # Non-overlap must yield each resampled point exactly once after warm-up.
    assert np.all(np.diff(trace["sample_indices"]) == 1), "Samples were duplicated or skipped"
    # Persistence affects alerts only. Context replacement already occurred
    # immediately in model.transition, independently of these run lengths.
    # A separate call per file resets persistence at each flight boundary.
    trace["alerts"], trace["run_lengths"], _ = consecutive_persistence(trace["raw_flags"], persistence)
    return trace


def trace_metrics(trace, channels):
    """Use PIC-VAE's predictive-median point statistic for physical-unit RMSE."""

    error = trace["median"] - trace["observed"]
    return {channel: {
        "crps": float(trace["crps"][:, i].mean()),
        "rmse": float(np.sqrt(np.mean(error[:, i] ** 2))),
        **{f"coverage_{level}": float(np.mean(
            (trace["observed"][:, i] >= trace[f"lower{level}"][:, i])
            & (trace["observed"][:, i] <= trace[f"upper{level}"][:, i])
        )) for level in (50, 90)},
        **{f"width_{level}": float(np.mean(trace[f"upper{level}"][:, i] - trace[f"lower{level}"][:, i])) for level in (50, 90)},
        "flagged_windows": int(trace["raw_flags"][:, i].sum()),
        "alert_windows": int(trace["alerts"][:, i].sum()),
        "gated_windows": int(trace["gate_applied"][:, i].sum()),
    } for i, channel in enumerate(channels)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("calibrate", "evaluate"):
        sub = commands.add_parser(command)
        sub.add_argument("--checkpoint", type=Path, required=True, help="Directory containing run.json and model.safetensors")
        sub.add_argument("--device", default="cpu")
        sub.add_argument("--output", type=Path)
    evaluate = commands.choices["evaluate"]
    evaluate.add_argument("--calibration", type=Path)
    evaluate.add_argument("--gate", action=argparse.BooleanOptionalAction, default=False)
    evaluate.add_argument("--persistence-windows", type=int, default=5)
    evaluate.add_argument("--split", choices=("val", "test"), default="test")
    evaluate.add_argument("--files", type=Path, nargs="+", help="Optional telemetry files, including corrupted copies with original run IDs")
    args = parser.parse_args(argv)
    checkpoint = args.checkpoint.resolve()
    model, config = load_checkpoint(checkpoint, args.device)
    print(f"Sampling: {config.sample_rate_hz:g} Hz; samples/window: {config.window_samples}; stride: {config.stride_seconds:g}s", flush=True)
    mean, std = model.channel_mean.cpu().numpy(), model.channel_std.cpu().numpy()
    if args.command == "calibrate":
        datasets = streaming_datasets(config, mean, std, "val")
        path = output_path(args.output or checkpoint.parent / "calibration.json")
        assert not path.exists(), f"Calibration already exists: {path}"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, calibrate(model, datasets, config, checkpoint))
        print(f"Saved nominal validation thresholds: {path}", flush=True)
        return
    assert args.persistence_windows >= 1
    calibration = args.calibration or checkpoint.parent / "calibration.json"
    # --no-gate disables replacement. The current CLI still loads calibration
    # because it reports threshold flags/alerts alongside the prediction metrics.
    thresholds = load_thresholds(calibration, model, config, checkpoint)
    datasets = streaming_datasets(config, mean, std, args.split, args.files)
    directory = output_path(args.output or checkpoint.parent / f"{args.split}_gate_{'on' if args.gate else 'off'}")
    directory.mkdir(parents=True, exist_ok=False)
    metrics, totals = [], []
    for index, dataset in enumerate(datasets):
        # Match batching across modes to match Monte Carlo draws before their histories diverge.
        torch.manual_seed(config.seed + 10_000 + index)
        trace = evaluate_file(model, dataset, config, thresholds, args.gate, args.persistence_windows)
        # Preserve the complete resampled observation for full-file plots. The
        # initial history and final partial window have no predictions/metrics.
        np.savez_compressed(
            directory / f"{dataset.file_path.stem}.npz", **trace,
            full_time_sec=dataset.elapsed_sec,
            full_observed=dataset.raw_x[:, model.output_indices],
        )
        metrics.append({
            "file": str(dataset.file_path), "file_samples": len(dataset.raw_x),
            "samples": len(trace["time_sec"]), "metrics": trace_metrics(trace, model.target_channels),
        })
        totals.append(trace)
        print(f"Evaluated {dataset.file_path.name}: {len(trace['time_sec'])} samples", flush=True)
    # Merge completed per-file traces for sample-weighted prediction metrics and
    # decision counts, without rerunning persistence across flight boundaries.
    merged = {key: np.concatenate([trace[key] for trace in totals]) for key in totals[0]}
    results = {
        "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_digest(checkpoint),
        "training_config": asdict(config), "gate": args.gate, "split": args.split,
        "trace_units": "physical",
        "point_statistic": "mc_predictive_median", "gate_replacement": "conditional_predictive_mean",
        "persistence_windows": args.persistence_windows,
        "persistence_seconds": args.persistence_windows * config.stride_seconds,
        "channels": model.target_channels, "contexts": model.context_nodes,
        "calibration": str(Path(calibration).resolve()), "thresholds": thresholds.cpu().tolist(),
        "metrics": trace_metrics(merged, model.target_channels), "files": metrics,
        "standardized_crps": float(np.mean(
            merged["crps"].mean(axis=0) / model.channel_std.cpu().numpy()[model.output_indices]
        )),
    }
    write_json(directory / "results.json", results)
    log_evaluation(config, checkpoint, results, directory)
    print(f"Saved evaluation: {directory}", flush=True)


if __name__ == "__main__":
    main()
