#!/usr/bin/env python3
"""Export publication-style RQ1 graph and temporal-only predictions."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np


matplotlib.use("Agg")
from matplotlib import pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.masked_reconstruction_eval import MaskedReconstructionEvaluator
from utils.streaming_evaluation import evaluate_streaming_split


DEFAULT_CHECKPOINT = Path(
    "outputs/experiments/new_graph_fb0_r30_src171236_20260907_115708/"
    "checkpoint_best_streaming_crps.pt"
)
DEFAULT_TEMPORAL_CHECKPOINT = Path(
    "outputs/experiments/temporal_only_fb0_r30_src171236_20260907_144205/"
    "checkpoint_best_streaming_crps.pt"
)
DEFAULT_OUTPUT_DIR = Path("outputs/rq1_chosen_plots")
SAMPLE_FILE = "Telemetry Log_2026-05-08_09-01-15UTC_mk2-31.txt"
SAMPLE_FIGURE = "rq1_r30_sample_reconstruction.png"
SAMPLE_START_SEC = 1700.0
SAMPLE_END_SEC = 3700.0
OBSERVED_COLOR = "#1f77b4"
GRAPH_COLOR = "#2ca02c"
TEMPORAL_COLOR = "#d62728"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--temporal-checkpoint",
        type=Path,
        default=DEFAULT_TEMPORAL_CHECKPOINT,
    )
    parser.add_argument(
        "--temporal-config",
        type=Path,
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--sample-only", action="store_true")
    return parser.parse_args()


def safe_stem(value: str) -> str:
    """Return a stable filesystem-safe plot stem."""

    return re.sub(r"[^A-Za-z0-9._-]+", "_", Path(value).stem).strip("_")


def reconstruction_figure(
    file_result: dict,
    channel_indices: tuple[int, ...],
    node_name: str,
) -> plt.Figure:
    """Plot physical ground truth and predictive median for one node."""

    time_sec = file_result["time_sec"]
    actual = file_result["actual"]
    median = file_result["median"]
    figure, axes = plt.subplots(
        len(channel_indices),
        1,
        figsize=(14.0, max(3.8, 3.5 * len(channel_indices))),
        squeeze=False,
        sharex=True,
    )

    for axis, channel_index in zip(axes[:, 0], channel_indices, strict=True):
        axis.plot(
            time_sec,
            actual[:, channel_index],
            color=OBSERVED_COLOR,
            linewidth=1.8,
        )
        axis.plot(
            time_sec,
            median[:, channel_index],
            color=GRAPH_COLOR,
            linewidth=1.8,
        )
        axis.tick_params(axis="both", labelsize=16)
        axis.grid(True, alpha=0.22)
        axis.set_xlabel("")
        axis.set_ylabel("")

    axes[0, 0].set_title(node_name, fontsize=22, pad=3)
    figure.tight_layout(pad=0.25)
    return figure


def combined_reconstruction_figure(
    graph_result: dict,
    temporal_result: dict,
    node_channels: tuple[tuple[str, int], ...],
) -> plt.Figure:
    """Compare graph and temporal-only predictions on a fixed excerpt."""

    np.testing.assert_allclose(
        graph_result["time_sec"],
        temporal_result["time_sec"],
        rtol=0.0,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        graph_result["actual"],
        temporal_result["actual"],
        rtol=0.0,
        atol=1e-7,
        equal_nan=True,
    )
    time_sec = graph_result["time_sec"]
    actual = graph_result["actual"]
    graph_median = graph_result["median"]
    graph_lower_90 = graph_result["intervals"][90]["lower"]
    graph_upper_90 = graph_result["intervals"][90]["upper"]
    temporal_median = temporal_result["median"]
    temporal_lower_90 = temporal_result["intervals"][90]["lower"]
    temporal_upper_90 = temporal_result["intervals"][90]["upper"]
    selected = (time_sec >= SAMPLE_START_SEC) & (time_sec <= SAMPLE_END_SEC)
    if not selected.any():
        raise ValueError(
            f"No samples lie between {SAMPLE_START_SEC:g} and "
            f"{SAMPLE_END_SEC:g} seconds"
        )
    time_sec = time_sec[selected]
    actual = actual[selected]
    graph_median = graph_median[selected]
    graph_lower_90 = graph_lower_90[selected]
    graph_upper_90 = graph_upper_90[selected]
    temporal_median = temporal_median[selected]
    temporal_lower_90 = temporal_lower_90[selected]
    temporal_upper_90 = temporal_upper_90[selected]
    figure, axes = plt.subplots(
        2,
        2,
        figsize=(14.0, 5.0),
        sharex=True,
        squeeze=False,
    )

    for panel_index, (axis, (node_name, channel_index)) in enumerate(zip(
        axes.flat,
        node_channels,
        strict=True,
    )):
        axis.fill_between(
            time_sec,
            temporal_lower_90[:, channel_index],
            temporal_upper_90[:, channel_index],
            color=TEMPORAL_COLOR,
            alpha=0.10,
            linewidth=0.0,
        )
        axis.fill_between(
            time_sec,
            graph_lower_90[:, channel_index],
            graph_upper_90[:, channel_index],
            color=GRAPH_COLOR,
            alpha=0.12,
            linewidth=0.0,
        )
        axis.plot(
            time_sec,
            temporal_median[:, channel_index],
            color=TEMPORAL_COLOR,
            linewidth=1.05,
            alpha=0.85,
            zorder=2,
        )
        axis.plot(
            time_sec,
            graph_median[:, channel_index],
            color=GRAPH_COLOR,
            linewidth=1.05,
            alpha=0.85,
            zorder=3,
        )
        axis.plot(
            time_sec,
            actual[:, channel_index],
            color=OBSERVED_COLOR,
            linewidth=0.75,
            zorder=4,
        )
        axis.text(
            0.02,
            0.95,
            f"({chr(ord('a') + panel_index)}) {node_name}",
            transform=axis.transAxes,
            fontsize=17,
            va="top",
            ha="left",
        )
        axis.tick_params(axis="both", labelsize=15)
        axis.grid(True, alpha=0.10)
        axis.set_xlim(SAMPLE_START_SEC, SAMPLE_END_SEC)
        central_values = np.concatenate(
            (
                actual[:, channel_index],
                graph_median[:, channel_index],
                temporal_median[:, channel_index],
            )
        )
        central_values = central_values[np.isfinite(central_values)]
        central_min = float(central_values.min())
        central_max = float(central_values.max())
        central_span = max(central_max - central_min, 1.0)
        axis.set_ylim(
            central_min - 0.04 * central_span,
            central_max + 0.04 * central_span,
        )
        axis.set_xlabel("")
        axis.set_ylabel("")

    figure.tight_layout(pad=0.20, h_pad=0.35, w_pad=0.65)
    return figure


def main() -> None:
    args = parse_args()
    graph_evaluator = MaskedReconstructionEvaluator(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        device=args.device,
    )
    num_samples = (
        graph_evaluator.config.streaming_evaluation_num_samples
        if args.num_samples is None
        else args.num_samples
    )
    if num_samples < 2:
        raise ValueError("num_samples must be at least 2")

    sample_path = graph_evaluator.config.data_dir / "test" / SAMPLE_FILE
    graph_results = evaluate_streaming_split(
        evaluator=graph_evaluator,
        split="test",
        num_samples=num_samples,
        batch_size=graph_evaluator.config.streaming_evaluation_batch_size,
        interval_levels=graph_evaluator.config.streaming_evaluation_interval_levels,
        seed_offset=100_000,
        file_paths=[sample_path] if args.sample_only else None,
    )
    temporal_evaluator = MaskedReconstructionEvaluator(
        config_path=args.temporal_config,
        checkpoint_path=args.temporal_checkpoint,
        device=args.device,
    )
    if (
        temporal_evaluator.target_channel_names
        != graph_evaluator.target_channel_names
    ):
        raise ValueError("Graph and temporal-only target channels do not match")
    temporal_sample_path = (
        temporal_evaluator.config.data_dir / "test" / SAMPLE_FILE
    )
    temporal_results = evaluate_streaming_split(
        evaluator=temporal_evaluator,
        split="test",
        num_samples=num_samples,
        batch_size=temporal_evaluator.config.streaming_evaluation_batch_size,
        interval_levels=(
            temporal_evaluator.config.streaming_evaluation_interval_levels
        ),
        seed_offset=100_000,
        file_paths=[temporal_sample_path] if args.sample_only else None,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    target_index = {
        channel_name: index
        for index, channel_name in enumerate(graph_evaluator.target_channel_names)
    }
    spec_by_name = {spec.name: spec for spec in graph_evaluator.node_specs}
    plot_count = 0
    graph_sample_result = None
    for file_result in graph_results["files"]:
        file_stem = safe_stem(file_result["file"])
        if file_result["file"] == SAMPLE_FILE:
            graph_sample_result = file_result
        for node_name in graph_evaluator.target_node_names:
            channel_indices = tuple(
                target_index[channel_name]
                for channel_name in spec_by_name[node_name].channels
            )
            figure = reconstruction_figure(
                file_result=file_result,
                channel_indices=channel_indices,
                node_name=node_name,
            )
            node_dir = args.output_dir / node_name
            node_dir.mkdir(parents=True, exist_ok=True)
            try:
                figure.savefig(
                    node_dir / f"{file_stem}.png",
                    dpi=300,
                    bbox_inches="tight",
                    pad_inches=0.03,
                )
            finally:
                plt.close(figure)
            plot_count += 1

    if graph_sample_result is None:
        raise FileNotFoundError(f"Sample test file was not evaluated: {SAMPLE_FILE}")
    temporal_sample_result = next(
        (
            file_result
            for file_result in temporal_results["files"]
            if file_result["file"] == SAMPLE_FILE
        ),
        None,
    )
    if temporal_sample_result is None:
        raise FileNotFoundError(
            f"Temporal-only sample test file was not evaluated: {SAMPLE_FILE}"
        )
    node_channels = []
    for node_name in graph_evaluator.target_node_names:
        channels = tuple(spec_by_name[node_name].channels)
        if len(channels) != 1:
            raise ValueError(
                "The combined RQ1 figure requires one channel per monitored node"
            )
        node_channels.append((node_name, target_index[channels[0]]))
    combined = combined_reconstruction_figure(
        graph_result=graph_sample_result,
        temporal_result=temporal_sample_result,
        node_channels=tuple(node_channels),
    )
    try:
        combined.savefig(
            args.output_dir / SAMPLE_FIGURE,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.03,
        )
    finally:
        plt.close(combined)

    summary = {
        "graph_checkpoint": str(args.checkpoint.resolve()),
        "graph_config": str(graph_evaluator.config_path),
        "temporal_checkpoint": str(args.temporal_checkpoint.resolve()),
        "temporal_config": str(temporal_evaluator.config_path),
        "evaluation_mode": graph_results["evaluation_mode"],
        "split": graph_results["split"],
        "num_samples": graph_results["num_samples"],
        "nodes": list(graph_evaluator.target_node_names),
        "test_files": [item["file"] for item in graph_results["files"]],
        "plot_count": plot_count,
        "sample_figure": SAMPLE_FIGURE,
        "graph_metrics": graph_results["metrics"],
        "temporal_metrics": temporal_results["metrics"],
    }
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    print(f"Saved {plot_count} plots to {args.output_dir}")


if __name__ == "__main__":
    main()
