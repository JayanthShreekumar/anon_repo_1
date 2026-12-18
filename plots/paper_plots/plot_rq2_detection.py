"""Plot anomaly panels by alpha and metric, with clean controls for FPR only."""

import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "plots/paper_plots/rq2"
NODES = (
    ("N", "Engine speed", "#B33F46"),
    ("D", "Injection duration", "#E6C200"),
    ("F", "Fuel rate", "#3568A6"),
    ("Y", "Exhaust-gas temperature", "#337A4F"),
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
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white",
                     "axes.edgecolor": "black", "axes.labelcolor": "black",
                     "text.color": "black", "xtick.color": "black",
                     "ytick.color": "black", "savefig.facecolor": "white"})
rho = [1, 2, 5, 10]
positions = np.arange(len(rho))
markers = ["o", "s", "^", "v"]

for alpha_index, alpha in enumerate((95, 99)):
    for metric_index, metric in enumerate(("TPR", "FPR")):
        anomalies = list(ANOMALIES)[1:] + (["Clean"] if metric == "FPR" else [])
        fig, axes = plt.subplots(1, len(anomalies), figsize=(2.5 * len(anomalies), 3.7),
                                 sharex=True, sharey=True,
                                 facecolor="white")
        for ax, anomaly in zip(axes.flat, anomalies):
            for (node, _, color), marker in zip(NODES, markers):
                values = data[node][anomaly][4 * alpha_index:4 * alpha_index + 4, metric_index]
                ax.plot(positions, values, color=color,
                        marker=marker, label=node,
                        linewidth=1.6, markersize=5, markerfacecolor="black")
            ax.set_facecolor("white")
            ax.set_xticks(positions, rho)
            ax.set_xlim(-0.18, 3.18)
            ax.set_ylim((50, 101) if metric == "TPR" else (-0.12, 6.2))
            ax.set_yticks([50, 60, 70, 80, 90, 100] if metric == "TPR" else range(7))
            ax.grid(color="black", alpha=0.12)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("0.5")
        fig.tight_layout(pad=0.3)
        for extension in ("png", "pdf"):
            fig.savefig(OUTPUT / f"alpha{alpha}_{metric.lower()}.{extension}", dpi=300,
                        facecolor="white")
        plt.close(fig)

print(f"Saved 4 RQ2 figures (anomaly panels by alpha and metric) in {OUTPUT}")
