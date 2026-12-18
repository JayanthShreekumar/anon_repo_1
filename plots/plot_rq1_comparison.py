"""Plot RQ1 RMSE and CRPS across seven test files for five fixed checkpoints."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "paper_plots/rq1"
MODELS = {
    "PIC-VAE": "outputs/window_length_ablation_20261019_202011/runs/"
    "window_length_ablation_w32s_d8_0p5hz_seed7_20261019_162134/streaming_test_metrics.json",
    "PIC-VAE\ntemporal only": "outputs/experiments/"
    "temporal_only_fb0_r30_src171236_20260907_144205/streaming_test_metrics.json",
    "Moirai\nSmall": "outputs/moirai/"
    "search11_small_w32_k16_20261022_113457_637668767/test_gate_off/results.json",
    "Moirai\nBase": "outputs/moirai/"
    "search11_base_w32_k8_20261022_113457_637668767/test_gate_off/results.json",
    "Moirai\nLarge": "outputs/moirai/"
    "search11_large_w32_k8_20261022_113457_637668767/test_gate_off/results.json",
}
# PIC-VAE and temporal-only: r30. Moirai: validation-best per size at 32 s
# (Small G13, K=16; Base G5 and Large G6, K=8).
NODES = (
    ("N", "RPMport", "Engine speed", "#FF355E"),
    ("D", "InjDurrationP", "Injection duration", "#FFF01F"),
    ("F", "HirthFuelRateP", "Fuel rate", "#00C8FF"),
    ("Y", "EGTp", "Exhaust-gas temperature", "#39FF14"),
)
METRICS = {"rmse": "masked_reconstruction_rmse", "crps": "crps"}
results = [json.loads((ROOT / path).read_text()) for path in MODELS.values()]
OUTPUT.mkdir(parents=True, exist_ok=True)
plt.style.use("dark_background")

for node, channel, title, color in NODES:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), facecolor="black")
    fig.suptitle(f"RQ1 · {node} · {title}", color=color, fontsize=15)
    for column, (metric, pic_metric) in enumerate(METRICS.items()):
        scores, pooled = [], []
        for result in results:
            files = sorted(result["files"], key=lambda item: Path(item["file"]).name)
            if "evaluation_mode" in result:
                scores.append([item["metrics"][f"{channel}/{pic_metric}"] for item in files])
                pooled.append(result["metrics"][f"{channel}/{pic_metric}"])
            else:
                scores.append([item["metrics"][channel][metric] for item in files])
                pooled.append(result["metrics"][channel][metric])

        ax = axes[column]
        ax.set_facecolor("black")
        positions = np.arange(len(MODELS))
        ax.boxplot(
            scores, positions=positions, widths=0.48, patch_artist=True,
            showfliers=False,
            boxprops={"facecolor": color + "40", "edgecolor": color, "linewidth": 1.6},
            medianprops={"color": "white", "linewidth": 1.6},
            whiskerprops={"color": color, "linewidth": 1.2},
            capprops={"color": color, "linewidth": 1.2},
        )
        # Fixed offsets display every file, including values beyond the whiskers.
        for position, values in zip(positions, scores):
            ax.scatter(
                position + np.linspace(-0.14, 0.14, len(values)), values,
                s=24, color=color, edgecolors="black", linewidths=0.4, zorder=3,
            )
        ax.scatter(positions, pooled, marker="D", s=40, color="white",
                   edgecolors="black", linewidths=0.6, zorder=4)
        ax.set_xticks(positions, list(MODELS), fontsize=9)
        ax.set_ylabel(f"{metric.upper()} (original sensor units) ↓")
        ax.set_title(metric.upper(), color=color, pad=10, fontsize=11)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="white", alpha=0.12)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("0.5")
    fig.text(0.5, 0.02,
             "7 test files · Box: IQR and median · Whiskers: 1.5 IQR · "
             "Dots: files · Diamonds: pooled score",
             ha="center", fontsize=8, color="0.8")
    fig.tight_layout(rect=(0, 0.06, 1, 0.92), w_pad=2)
    for extension in ("png", "pdf"):
        fig.savefig(OUTPUT / f"{node}_comparison.{extension}", dpi=300, facecolor="black")
    plt.close(fig)

print(f"Saved 4 RQ1 figures (1x2 panels per node) as PNG and PDF in {OUTPUT}")
