"""Plot full-file RQ1 traces in physical units and export per-channel metrics.

Reads saved evaluation outputs only: no checkpoint, telemetry, or model rerun
is needed. Observations include history and the final partial window; predictive
curves and intervals cover only the complete scored windows.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from moirai.config import output_path


METRICS = ("crps", "rmse", "coverage_50", "width_50", "coverage_90", "width_90")


def safe_name(value):
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")
    assert name not in ("", ".", ".."), f"Invalid output name: {value!r}"
    return name


def reconstruction_figure(trace, channel_index, channel, node, run_id):
    """Keep saved physical values unchanged; never normalize or re-scale them."""

    time, observed = trace["full_time_sec"], trace["full_observed"]
    indices = trace["sample_indices"]
    assert time.ndim == 1 and observed.ndim == 2 and len(time) == len(observed)
    assert np.isfinite(time).all() and np.isfinite(observed).all()
    assert np.all(np.diff(time) > 0)
    assert indices.ndim == 1 and np.issubdtype(indices.dtype, np.integer)
    assert len(indices) > 0 and 0 < indices[0] <= indices[-1] < len(time)
    assert np.all(np.diff(indices) == 1), "Scored samples must be contiguous and unique"
    np.testing.assert_allclose(trace["time_sec"], time[indices], rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(trace["observed"], observed[indices], rtol=1e-5, atol=1e-5)
    for key in ("median", "lower50", "upper50", "lower90", "upper90"):
        assert trace[key].shape == (len(indices), observed.shape[1])
        assert np.isfinite(trace[key]).all(), f"Nonfinite {key}"
    assert np.all(trace["lower90"] <= trace["lower50"])
    assert np.all(trace["lower50"] <= trace["median"])
    assert np.all(trace["median"] <= trace["upper50"])
    assert np.all(trace["upper50"] <= trace["upper90"])

    figure, axis = plt.subplots(figsize=(14, 4.5), layout="constrained")
    prediction_time = time[indices]
    end = time[-1] + (time[1] - time[0])
    axis.axvspan(time[0], prediction_time[0], color="0.9", label="History (unscored)")
    if indices[-1] + 1 < len(time):
        axis.axvspan(time[indices[-1] + 1], end, color="0.9", label="Partial window (unscored)")
    for level, alpha in ((90, 0.12), (50, 0.25)):
        axis.fill_between(
            prediction_time, trace[f"lower{level}"][:, channel_index],
            trace[f"upper{level}"][:, channel_index], color="#2e6fba", alpha=alpha,
            linewidth=0, label=f"{level}% predictive interval",
        )
    axis.plot(time, observed[:, channel_index], color="black", linewidth=1.0, label="Ground truth")
    axis.plot(prediction_time, trace["median"][:, channel_index], color="#2e6fba", linewidth=1.2, label="Moirai median")
    axis.set(xlim=(time[0], end), xlabel="Elapsed time (s)", ylabel="Original sensor units",
             title=f"{node}: {channel}\n{run_id}")
    axis.grid(alpha=0.2)
    axis.legend(ncol=3, fontsize=9)
    return figure


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-dir", type=Path, required=True, help="Directory containing results.json and per-file .npz traces")
    parser.add_argument("--output-dir", type=Path, help="New directory inside outputs/; defaults to EVALUATION_DIR/plots")
    args = parser.parse_args(argv)
    evaluation = args.evaluation_dir.resolve()
    results = json.loads((evaluation / "results.json").read_text())
    assert not results["gate"], "Use --no-gate evaluation for the RQ1 comparison"
    assert results["trace_units"] == "physical"
    channels = results["channels"]
    assert channels and len(set(channels)) == len(channels)
    assert set(results["metrics"]) == set(channels)
    # The recorded graph supplies labels; no mutable external TOML is consulted.
    nodes = {channel: node for node, spec in results["training_config"]["graph_config"]["nodes"].items()
             for channel in spec["channels"]}
    names = [safe_name(f"{nodes[channel]}_{channel}") for channel in channels]
    assert len(set(names)) == len(names), "Channel plot names collide"
    directory = output_path(args.output_dir or evaluation / "plots")
    directory.mkdir(parents=True, exist_ok=False)
    for file in results["files"]:
        run_id = Path(file["file"]).stem
        file_directory = directory / safe_name(run_id)
        file_directory.mkdir()
        with np.load(evaluation / f"{run_id}.npz", allow_pickle=False) as trace:
            assert trace["full_observed"].shape == (file["file_samples"], len(channels))
            assert len(trace["sample_indices"]) == file["samples"]
            for index, channel in enumerate(channels):
                figure = reconstruction_figure(trace, index, channel, nodes[channel], run_id)
                figure.savefig(file_directory / f"{names[index]}.png", dpi=300)
                figure.savefig(file_directory / f"{names[index]}.pdf")
                plt.close(figure)
        print(f"Plotted {run_id}: {len(channels)} channels", flush=True)
    # Copy the evaluator's pooled metrics, preserving precision. In particular,
    # pooled RMSE is not an average of per-file RMSEs; coverage remains a fraction.
    with (directory / "rq1_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("node", "channel", *METRICS))
        for channel in channels:
            writer.writerow((nodes[channel], channel, *(results["metrics"][channel][key] for key in METRICS)))
    print(f"Saved plots and RQ1 table: {directory}", flush=True)


if __name__ == "__main__":
    main()
