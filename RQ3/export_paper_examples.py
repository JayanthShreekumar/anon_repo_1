#!/usr/bin/env python3
"""Export selected RQ3 counterfactual examples as a 2-by-2 figure."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/vae_scm_matplotlib")

import matplotlib
import numpy as np


matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from RQ3.evaluate_counterfactuals import (
    EFFECT_COLOR,
    GROUND_TRUTH_COLOR,
    INTERVENTION_COLOR,
    REFERENCE_COLOR,
    stitch_windows,
)


DEFAULT_RESULTS = Path(
    "outputs/RQ3/new_graph_fb0_r30_src171236_20260907_115708_counterfactuals/"
    "counterfactual_results.npz"
)
DEFAULT_OUTPUT = Path("docs/rq3_r30_counterfactual_examples.png")
TRACE_LINE_WIDTH = 0.75
PREDICTION_LINE_WIDTH = 1.05


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--pairs", nargs=2, type=int, default=(16, 41))
    parser.add_argument("--labels", nargs=2, default=("a", "b"))
    return parser.parse_args()


def plot_example(
    axes: np.ndarray,
    factual_chunk: np.ndarray,
    control_chunk: np.ndarray,
    requested_action: np.ndarray,
    counterfactual_samples: np.ndarray,
    throttle_index: int,
    outcome_index: int,
    label: str,
) -> None:
    sample_rate_hz = 0.5
    stride_samples = factual_chunk.shape[-1]
    baseline_throttle = stitch_windows(
        control_chunk[:, throttle_index], stride_samples
    )
    baseline_outcome = stitch_windows(control_chunk[:, outcome_index], stride_samples)
    transition_throttle = stitch_windows(
        factual_chunk[:, throttle_index], stride_samples
    )
    transition_outcome = stitch_windows(
        factual_chunk[:, outcome_index], stride_samples
    )

    time = np.arange(len(baseline_throttle)) / sample_rate_hz
    action_start = len(baseline_throttle) - requested_action.shape[-1]
    action_time = np.concatenate(([time[action_start - 1]], time[action_start:]))
    connected_action = np.concatenate(
        ([baseline_throttle[action_start - 1]], requested_action)
    )

    counterfactual_mean = counterfactual_samples.mean(axis=0)
    counterfactual_low, counterfactual_high = np.quantile(
        counterfactual_samples, (0.05, 0.95), axis=0
    )
    connected_mean = np.concatenate(
        ([baseline_outcome[action_start - 1]], counterfactual_mean)
    )
    connected_low = np.concatenate(
        ([baseline_outcome[action_start - 1]], counterfactual_low)
    )
    connected_high = np.concatenate(
        ([baseline_outcome[action_start - 1]], counterfactual_high)
    )

    axes[0].plot(
        time,
        baseline_throttle,
        color=GROUND_TRUTH_COLOR,
        linewidth=TRACE_LINE_WIDTH,
    )
    axes[0].plot(
        time,
        transition_throttle,
        color=REFERENCE_COLOR,
        linewidth=TRACE_LINE_WIDTH,
    )
    axes[0].plot(
        action_time,
        connected_action,
        color=INTERVENTION_COLOR,
        linewidth=TRACE_LINE_WIDTH,
    )
    axes[0].set_ylabel(r"$C$")
    axes[0].text(
        0.01,
        0.88,
        f"({label})",
        transform=axes[0].transAxes,
        fontsize=10,
        va="top",
    )

    axes[1].plot(
        time,
        baseline_outcome,
        color=GROUND_TRUTH_COLOR,
        linewidth=TRACE_LINE_WIDTH,
    )
    axes[1].plot(
        time,
        transition_outcome,
        color=REFERENCE_COLOR,
        linewidth=TRACE_LINE_WIDTH,
    )
    axes[1].plot(
        action_time,
        connected_mean,
        color=EFFECT_COLOR,
        linewidth=PREDICTION_LINE_WIDTH,
        alpha=0.85,
    )
    axes[1].fill_between(
        action_time,
        connected_low,
        connected_high,
        color=EFFECT_COLOR,
        alpha=0.12,
        linewidth=0.0,
    )
    axes[1].set_ylabel(r"$Y$")

    for axis in axes:
        axis.grid(alpha=0.10)
        axis.margins(x=0.01)


def main() -> None:
    args = parse_args()
    results = np.load(args.results)
    channel_names = list(results["channel_names"])
    throttle_index = channel_names.index("HirthThrottleP")
    outcome_index = channel_names.index("EGTp")

    figure, axes = plt.subplots(
        2,
        2,
        figsize=(8.8, 2.4),
        sharex="col",
        squeeze=False,
    )
    for column, (pair_number, label) in enumerate(
        zip(args.pairs, args.labels, strict=True)
    ):
        index = pair_number - 1
        plot_example(
            axes[:, column],
            results["factual_chunks"][index],
            results["control_chunks"][index],
            results["requested_actions"][index, 0],
            results["counterfactual_outcome_samples"][index, :, 0],
            throttle_index,
            outcome_index,
            label,
        )

    for axis in axes[0]:
        axis.tick_params(labelbottom=False)
    axes[0, 1].set_ylabel("")
    axes[1, 1].set_ylabel("")
    figure.subplots_adjust(
        left=0.08,
        right=0.99,
        bottom=0.17,
        top=0.99,
        hspace=0.08,
        wspace=0.14,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(figure)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
