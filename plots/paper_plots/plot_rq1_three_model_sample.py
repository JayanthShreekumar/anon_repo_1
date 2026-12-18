"""Plot the original N/Y excerpt with PIC-VAE, temporal-only, and Moirai K=8."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "plots/paper_plots/rq1"
SOURCE = ROOT / "outputs/moirai/search11_small_w32_k8_20261022_113457_637668767/test_gate_off"
FILE = "Telemetry Log_2026-05-08_09-01-15UTC_mk2-31"
START, END = 1700, 3700
NODES = ("RPMport", "EGTp")
MODELS = (
    (SOURCE / f"{FILE}.npz", "#1f77b4", 0.10),
    (ROOT / "outputs/paper_plots/rq1/r30_temporal_sample_trace.npz", "#d62728", 0.10),
    (ROOT / "outputs/paper_plots/rq1/r30_sample_trace.npz", "#2ca02c", 0.12),
)
channels = json.loads((SOURCE / "results.json").read_text())["channels"]
traces = []
for path, color, opacity in MODELS:
    with np.load(path) as trace:
        selected = (trace["time_sec"] >= START) & (trace["time_sec"] <= END)
        names = trace["channels"].tolist() if "channels" in trace else channels
        columns = [names.index(channel) for channel in NODES]
        traces.append({key: trace[key][selected][:, columns]
                       for key in ("median", "lower90", "upper90")})
        traces[-1].update(time=trace["time_sec"][selected], color=color, opacity=opacity)
        if "observed" in trace:
            observed = trace["observed"][selected][:, columns]

OUTPUT.mkdir(parents=True, exist_ok=True)
plt.style.use("default")
fig, axes = plt.subplots(1, 2, figsize=(14, 3.2), sharex=True)
for column, ax in enumerate(axes):
    ax.text(0.02, 0.95, ("(a) N", "(b) Y")[column], transform=ax.transAxes,
            fontsize=17, va="top")
    for trace in traces:
        ax.fill_between(trace["time"], trace["lower90"][:, column],
                        trace["upper90"][:, column], color=trace["color"],
                        alpha=trace["opacity"], linewidth=0)
        ax.plot(trace["time"], trace["median"][:, column], color=trace["color"],
                linewidth=1.05, alpha=0.85, zorder=3)
    ax.plot(traces[0]["time"], observed[:, column], color="black",
            linewidth=0.75, zorder=4)
    central = np.concatenate([observed[:, column]] +
                             [trace["median"][:, column] for trace in traces])
    span = max(float(np.ptp(central)), 1)
    ax.set_ylim(float(central.min()) - 0.04 * span,
                float(central.max()) + 0.04 * span)
    ax.set_xlim(START, END)
    ax.set_xticks(np.arange(1750, END + 1, 250))
    ax.tick_params(labelsize=13)
    ax.grid(alpha=0.10)

fig.tight_layout(pad=0.3)
for extension in ("png", "pdf"):
    fig.savefig(OUTPUT / f"rq1_r30_sample_reconstruction_2_moirai_small_k8.{extension}",
                dpi=300, facecolor="white")
plt.close(fig)
print(f"Saved the two-column, three-model sample figure in {OUTPUT}")
