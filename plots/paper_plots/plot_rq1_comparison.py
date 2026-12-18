"""Plot RQ1 RMSE and CRPS across seven test files for three fixed checkpoints."""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "plots/paper_plots/rq1"
AUDIT = ROOT / "outputs/paper_plots/rq1"
MOIRAI_SUMMARY = json.loads((AUDIT / "moirai_16_32_aggregate.json").read_text())
# Use the fixed checkpoints reported in parentheses in the manuscript table.


def picvae_source(prefix):
    matches = sorted((ROOT / "outputs/experiments").glob(
        f"{prefix}_r30_*/streaming_test_metrics.json"))
    if len(matches) != 1:
        raise ValueError(f"Expected one result for {prefix} r30: {matches}")
    return matches[0]


def sensor_metric(result, channel, metric, record=None):
    metrics = (result if record is None else record)["metrics"]
    if "evaluation_mode" in result:
        return metrics[f"{channel}/{METRICS[metric]}"]
    return metrics[channel][metric]


MODELS = {
    "PIC-VAE": picvae_source("new_graph_fb0"),
    "PIC-VAE\ntemporal only": picvae_source("temporal_only_fb0"),
    "Moirai 1.1-R\nSmall": ROOT / MOIRAI_SUMMARY["selected_source"],
}
NODES = (
    ("N", "RPMport", "Engine speed", "#B33F46"),
    ("D", "InjDurrationP", "Injection duration", "#E6C200"),
    ("F", "HirthFuelRateP", "Fuel rate", "#3568A6"),
    ("Y", "EGTp", "Exhaust-gas temperature", "#337A4F"),
)
METRICS = {"rmse": "masked_reconstruction_rmse", "crps": "crps"}
results = {label: json.loads(path.read_text()) for label, path in MODELS.items()}
files = {label: {Path(record["file"]).name: record for record in result["files"]}
         for label, result in results.items()}
file_names = sorted(next(iter(files.values())))
if len(file_names) != 7 or any(sorted(records) != file_names for records in files.values()):
    raise ValueError("All checkpoints must evaluate the same seven test files")
for name in file_names:
    counts = {record.get("scored_time_samples", record.get("samples"))
              for records in files.values() for record in [records[name]]}
    if len(counts) != 1 or None in counts:
        raise ValueError(f"Scored sample counts differ for {name}: {counts}")
OUTPUT.mkdir(parents=True, exist_ok=True)
AUDIT.mkdir(parents=True, exist_ok=True)
plt.style.use("dark_background")
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white",
                     "axes.edgecolor": "black", "axes.labelcolor": "black",
                     "text.color": "black", "xtick.color": "black",
                     "ytick.color": "black", "savefig.facecolor": "white",
                     "pdf.fonttype": 42})

combined_fig, combined_axes = plt.subplots(2, 4, figsize=(10, 4.8), facecolor="white")
combined_fig.subplots_adjust(left=0.075, right=0.99, bottom=0.13, top=0.98,
                            wspace=0.45, hspace=0.24)
summary = {}
for index, (node, channel, title, color) in enumerate(NODES):
    row, node_column = divmod(index, 2)
    summary[node] = {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 2.7), facecolor="white")
    for column, (metric, pic_metric) in enumerate(METRICS.items()):
        scores, pooled = [], []
        for label, result in results.items():
            values = [sensor_metric(result, channel, metric, files[label][name])
                      for name in file_names]
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite {metric} for {label}, node {node}")
            scores.append(values)
            pooled.append(sensor_metric(result, channel, metric))
            summary[node].setdefault(label, {})[metric] = {
                "num_files": len(values), "file_mean": float(np.mean(values)),
                "file_sample_sd": float(np.std(values, ddof=1)), "pooled": pooled[-1],
            }

        positions = np.arange(len(MODELS))
        # Draw the same data in the node export and the combined paper figure.
        for ax in (axes[column], combined_axes[row, node_column + 2 * column]):
            ax.set_facecolor("white")
            ax.boxplot(
                scores, positions=positions, widths=0.48, patch_artist=True,
                showfliers=False,
                boxprops={"facecolor": color + "40", "edgecolor": color, "linewidth": 1.6},
                medianprops={"color": "0.2", "linewidth": 1.6},
                whiskerprops={"color": color, "linewidth": 1.2},
                capprops={"color": color, "linewidth": 1.2},
            )
            # Fixed offsets show the same seven test files in every model group.
            for position, values in zip(positions, scores):
                ax.scatter(
                    position + np.linspace(-0.14, 0.14, len(values)), values,
                    s=24, color=color, edgecolors="black", linewidths=0.4, zorder=3,
                )
            ax.scatter(positions, pooled, marker="D", s=40, color="white",
                       edgecolors="black", linewidths=0.6, zorder=4)
            # Shared model labels are added beneath the combined figure's columns.
            ax.set_xticks([])
            ax.margins(y=0.08)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.tick_params(axis="y", labelsize=10)
            ax.grid(axis="y", color="black", alpha=0.12)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("0.5")
    fig.tight_layout(pad=0.3)
    for extension in ("png", "pdf"):
        fig.savefig(OUTPUT / f"{node}_comparison.{extension}", dpi=300, facecolor="white")
    plt.close(fig)

for ax in combined_axes[1]:
    ax.set_xticks(np.arange(len(MODELS)), ["PIC-VAE", "Temporal\nonly", "Moirai\nSmall"],
                  fontsize=9)
    ax.tick_params(axis="x", length=0, pad=4)

for first_column, metric, offset in ((0, "RMSE", 0.035), (2, "CRPS", 0.025)):
    left = combined_axes[0, first_column].get_position().x0
    middle = (combined_axes[0, first_column].get_position().y1
              + combined_axes[1, first_column].get_position().y0) / 2
    combined_fig.text(left - offset, middle, metric, rotation=90,
                      ha="center", va="center", fontsize=11)
divider = (combined_axes[0, 1].get_position().x1
           + combined_axes[0, 2].get_position().x0) / 2
combined_fig.add_artist(Line2D([divider, divider], [0.04, 0.98],
                              transform=combined_fig.transFigure, color="0.65",
                              alpha=0.65, linestyle=":", linewidth=1.2))
for extension in ("png", "pdf"):
    combined_fig.savefig(OUTPUT / f"rq1_boxplots.{extension}", dpi=300, facecolor="white")
plt.close(combined_fig)

with (AUDIT / "comparison_test_files.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=(
        "model", "source", "file", "scored_samples", "node", "crps", "rmse"))
    writer.writeheader()
    for label, result in results.items():
        for name in file_names:
            record = files[label][name]
            for node, channel, _, _ in NODES:
                writer.writerow({
                    "model": label.replace("\n", " "),
                    "source": str(MODELS[label].relative_to(ROOT)), "file": name,
                    "scored_samples": record.get("scored_time_samples", record.get("samples")),
                    "node": node,
                    **{metric: sensor_metric(result, channel, metric, record) for metric in METRICS},
                })

(AUDIT / "comparison_sources.json").write_text(json.dumps({
    "point_unit": "test_file",
    "box": "median and quartiles across the same seven equally weighted test files",
    "diamond": "score pooled over all scored samples, matching the table's parentheses",
    "panels": {"left": "RMSE", "right": "CRPS"},
    "files": file_names,
    "models": {label: str(path.relative_to(ROOT)) for label, path in MODELS.items()},
    "summary": summary,
}, indent=2) + "\n")

print(f"Saved 4 node figures and the combined RQ1 figure (7 test files per fixed checkpoint) "
      f"as PNG and PDF in {OUTPUT}")
