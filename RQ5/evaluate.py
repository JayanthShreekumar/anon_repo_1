"""Nominal whole-file PIC-VAE evaluation using DAMADICS data and saved scaling."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from main import load_graph_config
from models import load_node_specs
from utils.checkpointing import load_checkpoint_config
from utils.masked_reconstruction_eval import MaskedReconstructionEvaluator
from utils.plotter import streaming_node_reconstruction_figure
from utils.streaming_evaluation import evaluate_streaming_split
from utils.training import choose_device, make_run_dir, set_seed, write_json
from utils.wandb_logger import finish_wandb, init_wandb
from utils.wr_scm_flow_setup import create_model_modules, resolve_masked_reconstruction_targets

from .data import DamadicsDataset


MODULE_NAMES = ("encoder", "affine_scm_flow", "temporal_prior", "decoder")


class DamadicsEvaluator(MaskedReconstructionEvaluator):
    """Reuse PIC-VAE's posterior states, prior sampling, and physical-unit CRPS.

    Only the data source differs. Each file initializes its own state; later
    windows carry observed posterior-mean states across inference batches.
    The nominal evaluate() path uses no gates or anomaly-holdout files.
    RQ5.anomaly separately reuses the inherited sequential gate methods.
    """

    def __init__(self, config, modules: dict, normalization: dict, datasets: dict) -> None:
        self.config, self.device = config, choose_device(config.device)
        self.config_path, self.checkpoint_path = config.graph_path, None
        self.channels = tuple(normalization["channels"])
        assert self.channels == tuple(load_graph_config(config.graph_path).channel_order())
        assert normalization["normalize"] == config.normalize
        self.train_dataset = SimpleNamespace(
            mean=np.asarray(normalization["mean"], dtype=np.float32),
            std=np.asarray(normalization["std"], dtype=np.float32),
            window_samples=normalization["window_samples"],
            stride_samples=normalization["stride_samples"],
        )
        assert self.train_dataset.window_samples == round(config.window_seconds * config.sample_rate_hz)
        assert self.train_dataset.stride_samples == round(config.stride_seconds * config.sample_rate_hz)
        self.transition_stride_samples = self.train_dataset.stride_samples
        self.transition_stride_seconds = config.stride_seconds
        self.node_specs = load_node_specs(config.graph_path, list(self.channels))
        self.target_node_names, self.target_channel_indices = resolve_masked_reconstruction_targets(
            config, self.node_specs
        )
        self.target_channel_names = tuple(self.channels[i] for i in self.target_channel_indices)
        for name in MODULE_NAMES:
            setattr(self, name, modules[name])
        self.datasets = datasets

    def make_streaming_dataset(self, file_path, streaming_stride_samples):
        path = Path(file_path)
        assert streaming_stride_samples == self.transition_stride_samples
        dataset = next(dataset for dataset in self.datasets.values() if path in dataset.files)
        # The existing debug limit applies to streaming too. Include the warm-up
        # window in addition to the requested number of scored batches.
        limit = self.config.max_eval_batches
        max_windows = 1 + limit * self.config.streaming_evaluation_batch_size if limit else 0
        return dataset.file_stream(path, max_windows=max_windows)

    def evaluate(self, split: str) -> dict:
        assert split in {"val", "test"}, "Only nominal validation/test are evaluated"
        result = evaluate_streaming_split(
            evaluator=self, split=split,
            num_samples=self.config.streaming_evaluation_num_samples,
            batch_size=self.config.streaming_evaluation_batch_size,
            interval_levels=self.config.streaming_evaluation_interval_levels,
            seed_offset=0 if split == "val" else 100_000,
            file_paths=self.datasets[split].files,
        )
        result["partial_evaluation"] = self.config.max_eval_batches > 0
        return result


def save_results(result: dict, directory: Path, epoch: int, *, traces: bool, plots: bool) -> dict:
    """Write pooled/per-file metrics, and optional original-scale traces/plots."""
    directory.mkdir(parents=True, exist_ok=True)
    summary = {key: value for key, value in result.items() if key != "files"}
    summary["epoch"] = epoch
    summary["files"] = [
        {key: item[key] for key in ("file", "scored_windows", "scored_time_samples",
                                   "initialization_samples", "trailing_unscored_samples", "metrics")}
        for item in result["files"]
    ]
    write_json(directory / "metrics.json", summary)
    rows = [{"file": item["file"], **item["metrics"]} for item in result["files"]]
    with (directory / "per_file_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for item in result["files"]:
        if traces:
            arrays = {name: item[name] for name in ("time_sec", "actual", "median", "crps")}
            arrays["target_names"] = np.asarray(result["target_names"])
            for level, bounds in item["intervals"].items():
                arrays.update({f"{bound}_{level}": values for bound, values in bounds.items()})
            np.savez_compressed(directory / f"{item['run_id']}.npz", **arrays)
        if plots:
            from matplotlib import pyplot as plt

            for index, channel in enumerate(result["target_names"]):
                fig = streaming_node_reconstruction_figure(
                    item, (index,), (channel,), channel, result["split"], epoch
                )
                # The shared helper's default title says 'gated rollout'. This
                # path is the nominal, teacher-forced masked predictor instead.
                fig.suptitle(f"{result['split']} masked prediction, epoch {epoch}\n"
                             f"{item['file']} | {channel}", fontsize=11)
                axis = fig.axes[0]
                axis.lines[0].set_color("black")
                axis.fill_between(item["time_sec"], item["intervals"][90]["lower"][:, index],
                                  item["intervals"][90]["upper"][:, index],
                                  color="#2e6fba", alpha=0.15, label="90% interval")
                axis.legend(loc="best", fontsize=8)
                fig.savefig(directory / f"{item['run_id']}_{channel}.png", dpi=150)
                plt.close(fig)
    return summary


def log_results(run, result: dict, directory: Path, epoch: int, *, plots: bool) -> None:
    if run is None:
        return
    prefix = f"streaming_{result['split']}"
    payload = {"epoch": epoch, f"{prefix}/partial_evaluation": result["partial_evaluation"],
               **{f"{prefix}/{key}": value for key, value in result["metrics"].items()}}
    if plots:
        import wandb

        for channel in result["target_names"]:
            table = wandb.Table(columns=["file", "scored_samples", "CRPS", "RMSE", "plot"])
            for item in result["files"]:
                table.add_data(item["file"], item["scored_time_samples"],
                               item["metrics"][f"{channel}/crps"],
                               item["metrics"][f"{channel}/masked_reconstruction_rmse"],
                               wandb.Image(str(directory / f"{item['run_id']}_{channel}.png")))
            payload[f"01_streaming/{result['split']}_{channel}_reconstruction_files"] = table
    run.log(payload)
    if result["split"] == "test":
        for key, value in result["metrics"].items():
            run.summary[f"{prefix}/{key}"] = value


def load_evaluator(checkpoint_path: Path, split: str, device: str | None = None):
    """Restore the checkpoint's exact graph, hyperparameters, splits and scaling."""
    assert split in {"val", "test"}
    checkpoint_path = checkpoint_path.resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert "normalization" in checkpoint and "split_files" in checkpoint, "Not an RQ5 checkpoint"
    config = load_checkpoint_config(checkpoint, checkpoint_path.parent / "graph.toml")
    if device is not None:
        config = replace(config, device=device)
    set_seed(config.seed, config.deterministic)
    normalization = checkpoint["normalization"]
    data = checkpoint["graph_config"]["data"]
    assert normalization["actuator"] == data["actuator"]
    split_dir = checkpoint_path.parent / "splits"
    for name, filenames in checkpoint["split_files"].items():
        assert (split_dir / f"{name}.txt").read_text().splitlines() == filenames, "Saved split changed"
    dataset = DamadicsDataset(
        split=split, data_dir=config.data_dir, split_dir=split_dir,
        actuator=normalization["actuator"], channels=tuple(normalization["channels"]),
        window_seconds=config.window_seconds, stride_seconds=config.stride_seconds,
        chunk_length=None, normalize=config.normalize,
        channel_mean=normalization["mean"], channel_std=normalization["std"],
    )
    specs = load_node_specs(config.graph_path, list(dataset.channels))
    modules = dict(zip(MODULE_NAMES, create_model_modules(
        config, specs, len(dataset.channels), dataset.window_samples, 1, choose_device(config.device)
    ), strict=True))
    for name, module in modules.items():
        module.load_state_dict(checkpoint[name])
    evaluator = DamadicsEvaluator(config, modules, normalization, {split: dataset})
    evaluator.checkpoint_path = checkpoint_path
    return evaluator, checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an RQ5 checkpoint on nominal files.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--device")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    evaluator, checkpoint = load_evaluator(args.checkpoint, args.split, args.device)
    config = evaluator.config
    if args.no_wandb:
        config = replace(config, wandb_enabled=False)
    directory = args.output_dir or make_run_dir(config.output_dir, f"evaluate_{args.split}")
    directory.mkdir(parents=True, exist_ok=False)
    context = SimpleNamespace(config=config, run_dir=directory, **{
        name: getattr(evaluator, name) for name in MODULE_NAMES
    })
    context.wandb_run = init_wandb(context)
    try:
        if context.wandb_run is not None:
            context.wandb_run.config.update({"damadics": checkpoint["graph_config"]["data"],
                                            "source_checkpoint": str(args.checkpoint.resolve())})
        result = evaluator.evaluate(args.split)
        plots = config.streaming_evaluation_plot_every > 0
        summary = save_results(result, directory, checkpoint["epoch"], traces=True, plots=plots)
        log_results(context.wandb_run, result, directory, checkpoint["epoch"], plots=plots)
        print(f"{args.split}: standardized CRPS={summary['metrics']['standardized_crps']:.6f}; {directory}")
    finally:
        finish_wandb(context)


if __name__ == "__main__":
    main()
