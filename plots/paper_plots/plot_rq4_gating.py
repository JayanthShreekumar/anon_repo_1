"""Plot RQ4 TPR and FPR versus persistence as separate compact figures."""

import csv
import hashlib
import json
import math
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "outputs/rq4/r30_gate_ablation_20261022_145659"
OUTPUT = ROOT / "plots/paper_plots/rq4"
AUDIT = ROOT / "outputs/paper_plots/rq4"
POLICIES = {
    "no_gate": ("No gate", "#B33F46"),
    "oracle_gate": ("Oracle gate", "#3568A6"),
    "gate": ("Our gating", "#337A4F"),
}
NODES = (("N", "Engine speed"), ("D", "Injection duration"),
         ("F", "Fuel rate"), ("Y", "Exhaust-gas temperature"))
ANOMALIES = {
    "zero": "Zero",
    "gaussian": r"Gaussian ($3\sigma$)",
    "positive_bias": r"Bias ($+2\sigma$)",
    "negative_bias": r"Bias ($-2\sigma$)",
}
ALPHAS = {95: "--", 99: "-"}
RHOS = (1, 2, 5, 10)
POLICY_MARKERS = {"no_gate": "^", "oracle_gate": "s", "gate": "o"}
TPR_SCALES = {"N": (94, 101, [95, 97.5, 100]), "D": (-3, 103, [0, 50, 100]),
              "F": (-3, 103, [0, 50, 100]), "Y": (79, 91, [80, 85, 90])}

config = json.loads((SOURCE / "config.json").read_text())
if config["threshold_percentiles"] != list(ALPHAS):
    raise ValueError("RQ4 threshold percentiles differ from the plotted settings")
if config["persistence_windows"] != list(RHOS):
    raise ValueError("RQ4 persistence settings differ from the plotted settings")

# Check every CSV coordinate against the original pooled integer counts.
points, sources = [], [SOURCE / "config.json"]
for policy in POLICIES:
    csv_path = SOURCE / policy / "paper_table.csv"
    aggregate_path = SOURCE / policy / "persistence_aggregate.json"
    sources.extend((csv_path, aggregate_path))
    aggregate = {}
    for record in json.loads(aggregate_path.read_text()):
        if record["anomaly_type"] not in ANOMALIES:
            continue
        if record["injected_sensor"] != record["reported_sensor"]:
            continue
        key = (record["reported_sensor"], record["anomaly_type"],
               record["threshold_percentile"], record["persistence"])
        if key in aggregate:
            raise ValueError(f"Duplicate pooled-count record: {policy}, {key}")
        aggregate[key] = record
    with csv_path.open(newline="") as handle:
        for record in csv.DictReader(handle):
            if record["anomaly"] not in ANOMALIES:
                continue
            if record["node"] not in dict(NODES):
                raise ValueError(f"Unexpected monitored node: {record['node']}")
            for alpha in ALPHAS:
                for rho in RHOS:
                    counts = aggregate[record["sensor"], record["anomaly"], alpha, rho]
                    if counts["seed_count"] != len(config["seeds"]):
                        raise ValueError("Pooled result does not include all inference seeds")
                    point = {"policy": policy, "node": record["node"],
                             "anomaly": record["anomaly"], "alpha": alpha, "rho": rho}
                    for metric, numerator, denominator in (
                        ("tpr", "total_fault_alerts", "total_fault_windows"),
                        ("fpr", "total_clean_alerts", "total_clean_windows"),
                    ):
                        value = float(record[f"p{alpha}_rho{rho}_{metric}_percent"])
                        expected = 100 * counts[numerator] / counts[denominator]
                        if not math.isfinite(value) or not 0 <= value <= 100:
                            raise ValueError(f"Invalid percentage: {point}, {metric}")
                        if not math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-10):
                            raise ValueError(f"CSV disagrees with pooled counts: {point}, {metric}")
                        point[f"{metric}_percent"] = value
                    points.append(point)

lookup = {(p["policy"], p["node"], p["anomaly"], p["alpha"], p["rho"]): p
          for p in points}
expected_points = len(POLICIES) * len(NODES) * len(ANOMALIES) * len(ALPHAS) * len(RHOS)
if len(points) != expected_points or len(lookup) != expected_points:
    raise ValueError("The plot must contain one point for every requested combination")

OUTPUT.mkdir(parents=True, exist_ok=True)
AUDIT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "0.5", "axes.labelcolor": "black", "text.color": "black",
    "xtick.color": "black", "ytick.color": "black", "savefig.facecolor": "white",
    "font.size": 10, "pdf.fonttype": 42,
})
policy_handles = [Line2D([], [], color=color, linewidth=1.6, label=label,
                        marker=POLICY_MARKERS[policy], markersize=4,
                        markerfacecolor="white")
                  for policy, (label, color) in POLICIES.items()]
alpha_handles = [Line2D([], [], color="0.25", linestyle=style, linewidth=1.4,
                       label=rf"$\alpha={alpha}$") for alpha, style in ALPHAS.items()]
for metric in ("tpr", "fpr"):
    fig = plt.figure(figsize=(9.6, 5.0))
    layout = fig.add_gridspec(4, 4, left=0.125, right=0.99, bottom=0.17, top=0.94,
                             wspace=0.28, hspace=0.13)
    axes = []
    shared_x = None
    for row, anomaly in enumerate(ANOMALIES):
        axes.append([])
        for column, (node, _) in enumerate(NODES):
            shared_y = (axes[0][column] if row > 0 else None) if metric == "tpr" else (
                axes[0][0] if row > 0 or column > 0 else None)
            ax = fig.add_subplot(layout[row, column],
                                 sharex=shared_x, sharey=shared_y)
            if shared_x is None:
                shared_x = ax
            axes[row].append(ax)
            low, high, ticks = (TPR_SCALES[node] if metric == "tpr"
                                else (-0.16, 6.16, [0, 2, 4, 6]))
            for policy, (label, color) in POLICIES.items():
                for alpha, linestyle in ALPHAS.items():
                    values = [lookup[policy, node, anomaly, alpha, rho][f"{metric}_percent"]
                              for rho in RHOS]
                    if not all(low <= value <= high for value in values):
                        raise ValueError(f"Axis would clip data: {metric}, {node}, {anomaly}")
                    ax.plot(RHOS, values, color=color, linestyle=linestyle, linewidth=1.4,
                            marker=POLICY_MARKERS[policy], markersize=4,
                            markerfacecolor="white", markeredgewidth=1.0)
            ax.set_xlim(0.5, 10.5)
            ax.set_ylim(low, high)
            ax.set_xticks(RHOS)
            ax.set_yticks(ticks)
            ax.tick_params(labelsize=10, length=2.5, pad=2, labelbottom=row == 3,
                           labelleft=metric == "tpr" or column == 0)
            ax.grid(color="black", alpha=0.10, linewidth=0.6)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            if row == 0:
                ax.set_title(f"${node}$", fontsize=12, pad=4)
        position = axes[row][0].get_position()
        fig.text(0.055, (position.y0 + position.y1) / 2, ANOMALIES[anomaly],
                 rotation=90, ha="center", va="center", fontsize=9.5)

    middle = (axes[0][0].get_position().y1 + axes[-1][0].get_position().y0) / 2
    fig.text(0.012, middle, f"{metric.upper()} (%)", rotation=90,
             ha="center", va="center", fontsize=12)
    fig.text(0.5575, 0.09, r"Persistence $\rho$ (windows)",
             ha="center", va="center", fontsize=11)
    fig.legend(handles=policy_handles + alpha_handles, loc="lower center",
               bbox_to_anchor=(0.5575, 0.01), ncol=5, frameon=False, fontsize=10,
               handlelength=2.2, handletextpad=0.5, columnspacing=1.4, borderaxespad=0)
    for extension in ("png", "pdf"):
        path = OUTPUT / f"rq4_gating_{metric}_vs_persistence.{extension}"
        fig.savefig(path, dpi=300,
                    bbox_inches="tight", pad_inches=0.03)
        shutil.copyfile(path, AUDIT / path.name)
    plt.close(fig)

with (AUDIT / "gating_persistence_points.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(points[0]))
    writer.writeheader()
    writer.writerows(points)
(AUDIT / "gating_persistence_sources.json").write_text(json.dumps({
    "rows": list(ANOMALIES), "columns": [node for node, _ in NODES],
    "policies": {key: {"label": label, "color": color}
                 for key, (label, color) in POLICIES.items()},
    "alpha_linestyles": ALPHAS, "policy_markers": POLICY_MARKERS,
    "x": "persistence rho (windows)", "rho_values": RHOS,
    "y": {"tpr": "pooled TPR (%)", "fpr": "pooled FPR (%)"},
    "layout": {"figures": ["rq4_gating_tpr_vs_persistence", "rq4_gating_fpr_vs_persistence"],
               "grid": "4x4 per figure", "legend": "shared within each figure"},
    "limits": {"rho": [0.5, 10.5], "fpr": [-0.16, 6.16],
               "tpr_by_node": {node: list(scale[:2]) for node, scale in TPR_SCALES.items()}},
    "pooling": "Sum window counts across ten seeds before calculating rates",
    "seeds": config["seeds"], "checkpoint": config["checkpoint"],
    "point_count": len(points), "clean_controls_included": False,
    "sources": [{"path": str(path.relative_to(ROOT)),
                 "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                for path in sources],
}, indent=2) + "\n")

print(f"Saved separate compact RQ4 TPR and FPR figures as PNG and PDF; "
      f"verified {len(points)} points against pooled counts.")
