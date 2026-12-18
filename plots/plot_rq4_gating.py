"""Compare three gating policies within each node/anomaly panel."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/rq4/r30_gate_ablation_20261022_145659"
OUTPUT = ROOT / "paper_plots/rq4"
POLICIES = {"no_gate": ("No gate", ":", "^"), "gate": ("Gate", "-", "o"),
            "oracle_gate": ("Oracle gate", "--", "s")}
NODES = (("N", "#FF355E"), ("D", "#FFF01F"),
         ("F", "#00C8FF"), ("Y", "#39FF14"))
ANOMALIES = {"zero": "Zero", "gaussian": "Gaussian", "positive_bias": r"$+2\sigma$",
             "negative_bias": r"$-2\sigma$", "clean": "Clean"}
rho = [1, 2, 5, 10]
positions = range(len(rho))

# These full-precision CSVs supply the RQ4 table in more_exp.tex.
data = {}
for policy in POLICIES:
    with (SOURCE / policy / "paper_table.csv").open(newline="") as handle:
        for record in csv.DictReader(handle):
            data[policy, record["node"], record["anomaly"]] = record

OUTPUT.mkdir(parents=True, exist_ok=True)
plt.style.use("dark_background")
for alpha in (95, 99):
    for metric in ("tpr", "fpr"):
        anomalies = list(ANOMALIES) if metric == "fpr" else list(ANOMALIES)[:-1]
        fig, axes = plt.subplots(4, len(anomalies), figsize=(3.2 * len(anomalies), 6.2),
                                 sharex=True, sharey=True, facecolor="black")
        fig.suptitle(f"RQ4 · Gating ablation · {metric.upper()} · "
                     + rf"$\alpha={alpha}$", fontsize=14, y=0.98)
        for row, (node, color) in enumerate(NODES):
            for column, anomaly in enumerate(anomalies):
                ax = axes[row, column]
                for policy, (label, linestyle, marker) in POLICIES.items():
                    record = data[policy, node, anomaly]
                    values = [float(record[f"p{alpha}_rho{p}_{metric}_percent"]) for p in rho]
                    ax.plot(positions, values, color=color, linestyle=linestyle,
                            marker=marker, linewidth=1.5, markersize=5,
                            markerfacecolor="black")
                if row == 0:
                    ax.set_title(ANOMALIES[anomaly], fontsize=11, pad=9)
                if column == 0:
                    ax.set_ylabel(node, color=color, fontsize=12, rotation=0, labelpad=20)
                ax.set_facecolor("black")
                ax.set_xticks(positions, rho)
                ax.set_xlim(-0.18, 3.18)
                ax.set_ylim((-2, 102) if metric == "tpr" else (-0.12, 6.2))
                ax.set_yticks([0, 50, 100] if metric == "tpr" else [0, 2, 4, 6])
                ax.grid(color="white", alpha=0.12)
                ax.set_axisbelow(True)
                ax.spines[["top", "right"]].set_visible(False)
                ax.spines[["left", "bottom"]].set_color("0.5")
        handles = [Line2D([], [], color="white", linestyle=linestyle, marker=marker,
                          markerfacecolor="black", label=label)
                   for label, linestyle, marker in POLICIES.values()]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.94),
                   ncol=3, frameon=False, fontsize=10)
        fig.supxlabel(r"Persistence $\rho$ (windows)", y=0.05, fontsize=11)
        fig.supylabel(f"{metric.upper()} (%) · "
                      + ("higher is better" if metric == "tpr" else "lower is better"),
                      x=0.01, fontsize=11)
        fig.text(0.5, 0.015, "Rates pooled over 10 seeds · Equally spaced persistence settings · "
                 "Oracle selects states; alerts use CRPS", ha="center", fontsize=8, color="0.8")
        fig.subplots_adjust(left=0.08, right=0.99, bottom=0.14, top=0.82,
                            hspace=0.18, wspace=0.12)
        for extension in ("png", "pdf"):
            fig.savefig(OUTPUT / f"alpha{alpha}_{metric}.{extension}", dpi=300,
                        facecolor="black")
        plt.close(fig)

print(f"Saved 4 RQ4 gating figures as PNG and PDF in {OUTPUT}")
