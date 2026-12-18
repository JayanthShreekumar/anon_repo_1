"""Plot Moirai on the exact file and time excerpt of the r30 sample figure."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/moirai/search11_small_w32_k16_20261022_113457_637668767/test_gate_off"
OUTPUT = ROOT / "paper_plots/rq1"
FILE = "Telemetry Log_2026-05-08_09-01-15UTC_mk2-31"
START, END = 1700, 3700
NODES = (("N", "RPMport"), ("D", "InjDurrationP"),
         ("F", "HirthFuelRateP"), ("Y", "EGTp"))
metadata = json.loads((SOURCE / "results.json").read_text())
with np.load(SOURCE / f"{FILE}.npz") as trace:
    selected = (trace["time_sec"] >= START) & (trace["time_sec"] <= END)
    time = trace["time_sec"][selected]
    observed = trace["observed"][selected]
    median = trace["median"][selected]
    lower = trace["lower90"][selected]
    upper = trace["upper90"][selected]

OUTPUT.mkdir(parents=True, exist_ok=True)
# Match the original sample figure's white background and four-panel layout.
plt.style.use("default")
fig, axes = plt.subplots(2, 2, figsize=(14, 5.8), sharex=True)
for panel, (ax, (node, channel)) in enumerate(zip(axes.flat, NODES)):
    column = metadata["channels"].index(channel)
    ax.plot(time, observed[:, column], color="#1f77b4", linewidth=0.85,
            label="Observed", zorder=3)
    ax.plot(time, median[:, column], color="#ff7f0e", linewidth=1.1,
            label="Moirai Small (K=16)", zorder=2)
    ax.fill_between(time, lower[:, column], upper[:, column], color="#ff7f0e",
                    alpha=0.14, linewidth=0, label="90% predictive interval")
    ax.text(0.02, 0.95, f"({chr(97 + panel)}) {node}", transform=ax.transAxes,
            fontsize=17, va="top")
    ax.set_xlim(START, END)
    ax.set_xticks(np.arange(1750, END + 1, 250))
    # As in the original figure, use the observed/median range for legibility.
    central = np.concatenate((observed[:, column], median[:, column]))
    span = max(float(np.ptp(central)), 1)
    ax.set_ylim(float(central.min()) - 0.04 * span, float(central.max()) + 0.04 * span)
    ax.tick_params(labelsize=13)
    ax.grid(alpha=0.10)

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=11)
fig.supxlabel("Elapsed time (s)", y=0.06, fontsize=12)
fig.text(0.5, 0.012, "Same 1700–3700 s test excerpt · Saved gate-off predictions · "
         "Interval bounds can extend beyond the displayed axes", ha="center", fontsize=9)
fig.tight_layout(rect=(0, 0.10, 1, 0.92), pad=0.3, h_pad=0.4, w_pad=0.7)
for extension in ("png", "pdf"):
    fig.savefig(OUTPUT / f"rq1_r30_sample_reconstruction_moirai.{extension}",
                dpi=300, facecolor="white")
plt.close(fig)
print(f"Saved separate Moirai sample figure in {OUTPUT}")
