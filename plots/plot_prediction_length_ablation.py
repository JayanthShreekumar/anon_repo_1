"""Plot pooled RMSE and CRPS for the nine r30 prediction-window configurations."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "paper_plots/prediction_length_ablation"
BASE = ROOT / "outputs/window_length_ablation_20261019_202011/runs"
EXTENSION = ROOT / "outputs/ablation_extension_20261026_143933/runs"
RUNS = {
    (8, 8): EXTENSION / "window_length_ablation_0p5hz_w8s_d8_seed7_20261026_104726",
    (8, 2): EXTENSION / "window_length_ablation_0p5hz_w8s_d2_seed7_20261026_104715",
    (16, 8): BASE / "window_length_ablation_w16s_d8_0p5hz_seed7_20261019_162134",
    (16, 4): BASE / "window_length_ablation_w16s_d4_0p5hz_seed7_20261019_162134",
    (32, 8): BASE / "window_length_ablation_w32s_d8_0p5hz_seed7_20261019_162134",
    (64, 8): BASE / "window_length_ablation_w64s_d8_0p5hz_seed7_20261019_162134",
    (64, 16): BASE / "window_length_ablation_w64s_d16_0p5hz_seed7_20261019_162134",
    (128, 8): EXTENSION / "window_length_ablation_0p5hz_w128s_d8_seed7_20261026_111454",
    (128, 32): EXTENSION / "window_length_ablation_0p5hz_w128s_d32_seed7_20261026_111525",
}
NODES = (
    ("N", "RPMport", "Engine speed", "#FF355E"),
    ("D", "InjDurrationP", "Injection duration", "#FFF01F"),
    ("F", "HirthFuelRateP", "Fuel rate", "#00C8FF"),
    ("Y", "EGTp", "Exhaust-gas temperature", "#39FF14"),
)
WINDOWS = [8, 16, 32, 64, 128]
METRICS = {"RMSE": "masked_reconstruction_rmse", "CRPS": "crps"}
results = {key: json.loads((path / "streaming_test_metrics.json").read_text())
           for key, path in RUNS.items()}
OUTPUT.mkdir(parents=True, exist_ok=True)
plt.style.use("dark_background")

for node, channel, title, color in NODES:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), facecolor="black")
    fig.suptitle(f"Prediction-window ablation · {node} · {title}", color=color, fontsize=15)
    for ax, (metric, key) in zip(axes, METRICS.items()):
        for fixed_dim, linestyle, marker, label in (
            (True, "-", "o", r"Fixed $d=8$"),
            (False, "--", "s", r"Fixed $L/d=2$"),
        ):
            values = [results[window, 8 if fixed_dim else window // 4]["metrics"]
                      [f"{channel}/{key}"] for window in WINDOWS]
            ax.plot(WINDOWS, values, color=color, linestyle=linestyle, marker=marker,
                    linewidth=1.8, markersize=6, label=label,
                    markerfacecolor=color if fixed_dim else "black")
        ax.set_facecolor("black")
        ax.set_xscale("log", base=2)
        ax.set_xticks(WINDOWS, [str(window) for window in WINDOWS])
        ax.set_xlabel("Prediction window duration (s)")
        ax.set_ylabel(f"{metric} (original sensor units) ↓")
        ax.axvline(32, color="white", alpha=0.2, linestyle=":", linewidth=1)
        ax.grid(color="white", alpha=0.12)
        ax.set_axisbelow(True)
        ax.margins(y=0.15)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("0.5")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.91),
               ncol=2, frameon=False, fontsize=10)
    fig.text(0.5, 0.02, "0.5 Hz · Seed 7 · Scores pooled across 7 test files · "
             "Shared reference at 32 s", ha="center", fontsize=8, color="0.8")
    fig.tight_layout(rect=(0, 0.06, 1, 0.81), w_pad=2)
    for extension in ("png", "pdf"):
        fig.savefig(OUTPUT / f"{node}_prediction_length_ablation.{extension}", dpi=300,
                    facecolor="black")
    plt.close(fig)

print(f"Saved 4 prediction-window figures (9 configurations) as PNG and PDF in {OUTPUT}")
