"""Plot anomaly panels by alpha and metric, with clean controls for FPR only."""

import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "paper_plots/rq2"
NODES = (
    ("N", "Engine speed", "#FF355E"),
    ("D", "Injection duration", "#FFF01F"),
    ("F", "Fuel rate", "#00C8FF"),
    ("Y", "Exhaust-gas temperature", "#39FF14"),
)
ANOMALIES = {"Clean": "Clean", "$0$": "Zero", "G": "Gaussian",
             r"$+2\sigma$": r"$+2\sigma$", r"$-2\sigma$": r"$-2\sigma$"}

# Read the published percentages directly, preserving its alpha/rho ordering.
table = (ROOT / "docs/PIC-VAE.tex").read_text().split(
    r"\label{tab:rq2-anomaly-detection}", 1
)[1].split(r"\end{table*}", 1)[0]
data = {node: {} for node, _, _ in NODES}
for line in table.splitlines():
    match = re.match(r"\s*\$([NDFY])\$\s*&\s*(.*?)\s*&\s*(.*?)\\\\", line)
    if match:
        node, anomaly, values = match.groups()
        data[node][anomaly] = np.array([
            np.nan if value.strip() == "--" else float(value)
            for value in values.split("&")
        ]).reshape(8, 2)

OUTPUT.mkdir(parents=True, exist_ok=True)
plt.style.use("dark_background")
rho = [1, 2, 5, 10]
positions = np.arange(len(rho))
markers = ["o", "s", "^", "v"]

for alpha_index, alpha in enumerate((95, 99)):
    for metric_index, metric in enumerate(("TPR", "FPR")):
        anomalies = list(ANOMALIES)[1:] + (["Clean"] if metric == "FPR" else [])
        fig, axes = plt.subplots(1, len(anomalies), figsize=(2.5 * len(anomalies), 3.7),
                                 sharex=True, sharey=True,
                                 facecolor="black")
        fig.suptitle(f"RQ2 · {metric} · " + rf"$\alpha={alpha}$", fontsize=15, y=0.98)
        for ax, anomaly in zip(axes.flat, anomalies):
            for (node, _, color), marker in zip(NODES, markers):
                values = data[node][anomaly][4 * alpha_index:4 * alpha_index + 4, metric_index]
                ax.plot(positions, values, color=color,
                        marker=marker, label=node,
                        linewidth=1.6, markersize=5, markerfacecolor="black")
            ax.set_facecolor("black")
            ax.set_title(ANOMALIES[anomaly], fontsize=11, pad=8)
            ax.set_xticks(positions, rho)
            ax.set_xlim(-0.18, 3.18)
            ax.set_ylim((50, 101) if metric == "TPR" else (-0.12, 6.2))
            ax.set_yticks([50, 60, 70, 80, 90, 100] if metric == "TPR" else range(7))
            ax.grid(color="white", alpha=0.12)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("0.5")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.905),
                   ncol=4, frameon=False, fontsize=10)
        fig.supxlabel(r"Persistence $\rho$ (windows)", y=0.07, fontsize=10)
        fig.supylabel(f"{metric} (%) · " + ("higher is better" if metric == "TPR"
                                           else "lower is better"), x=0.012, fontsize=10)
        note = "Equally spaced persistence settings · Rates pooled over 10 seeds"
        fig.text(0.5, 0.012, note,
                 ha="center", color="0.8", fontsize=8)
        fig.subplots_adjust(left=0.085, right=0.99, bottom=0.24, top=0.71, wspace=0.12)
        for extension in ("png", "pdf"):
            fig.savefig(OUTPUT / f"alpha{alpha}_{metric.lower()}.{extension}", dpi=300,
                        facecolor="black")
        plt.close(fig)

print(f"Saved 4 RQ2 figures (anomaly panels by alpha and metric) in {OUTPUT}")
