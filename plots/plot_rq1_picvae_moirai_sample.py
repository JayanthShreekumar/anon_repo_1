"""Compare PIC-VAE and Moirai on the original r30 excerpt."""

import json
import sys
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
CHECKPOINT = ROOT / "outputs/window_length_ablation_20261019_202011/runs/" \
    "window_length_ablation_w32s_d8_0p5hz_seed7_20261019_162134/checkpoint_best_streaming_crps.pt"
CACHE = ROOT / "outputs/paper_plots/rq1/r30_sample_trace.npz"

if not CACHE.exists():
    # This recorded-config checkpoint has tensor-identical weights to r30.
    sys.path.insert(0, str(ROOT))
    import torch
    from utils.masked_reconstruction_eval import MaskedReconstructionEvaluator
    from utils.streaming_evaluation import evaluate_streaming_split

    torch.set_num_threads(2)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    print("Evaluating PIC-VAE on the selected file (CPU) ...", flush=True)
    evaluator = MaskedReconstructionEvaluator(CHECKPOINT, device="cpu")
    result = evaluate_streaming_split(
        evaluator, split="test", num_samples=300,
        batch_size=evaluator.config.streaming_evaluation_batch_size,
        interval_levels=(0.5, 0.9), seed_offset=100_000,
        file_paths=[evaluator.config.data_dir / "test" / f"{FILE}.txt"],
    )["files"][0]
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, time_sec=result["time_sec"], actual=result["actual"],
                        median=result["median"], lower90=result["intervals"][90]["lower"],
                        upper90=result["intervals"][90]["upper"],
                        channels=evaluator.target_channel_names,
                        checkpoint=str(CHECKPOINT), num_samples=300, seed_offset=100_000)

metadata = json.loads((SOURCE / "results.json").read_text())
with np.load(SOURCE / f"{FILE}.npz") as trace:
    selected = (trace["time_sec"] >= START) & (trace["time_sec"] <= END)
    time = trace["time_sec"][selected]
    observed = trace["observed"][selected]
    median = trace["median"][selected]
    lower = trace["lower90"][selected]
    upper = trace["upper90"][selected]
with np.load(CACHE) as trace:
    indices = np.searchsorted(trace["time_sec"], time)
    pic_channels = trace["channels"].tolist()
    pic_median = trace["median"][indices]
    pic_lower = trace["lower90"][indices]
    pic_upper = trace["upper90"][indices]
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
    pic_column = pic_channels.index(channel)
    ax.plot(time, pic_median[:, pic_column], color="#2ca02c", linewidth=1.05,
            label="PIC-VAE", zorder=3)
    ax.fill_between(time, lower[:, column], upper[:, column], color="#ff7f0e",
                    alpha=0.10, linewidth=0)
    ax.fill_between(time, pic_lower[:, pic_column], pic_upper[:, pic_column],
                    color="#2ca02c", alpha=0.12, linewidth=0)
    ax.text(0.02, 0.95, f"({chr(97 + panel)}) {node}", transform=ax.transAxes,
            fontsize=17, va="top")
    ax.set_xlim(START, END)
    ax.set_xticks(np.arange(1750, END + 1, 250))
    # As in the original figure, use the observed/median range for legibility.
    central = np.concatenate((observed[:, column], median[:, column], pic_median[:, pic_column]))
    span = max(float(np.ptp(central)), 1)
    ax.set_ylim(float(central.min()) - 0.04 * span, float(central.max()) + 0.04 * span)
    ax.tick_params(labelsize=13)
    ax.grid(alpha=0.10)

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=11)
fig.supxlabel("Elapsed time (s)", y=0.06, fontsize=12)
fig.text(0.5, 0.012, "Same 1700–3700 s test excerpt · Shading: 90% predictive intervals · "
         "Interval bounds can extend beyond the displayed axes", ha="center", fontsize=9)
fig.tight_layout(rect=(0, 0.10, 1, 0.92), pad=0.3, h_pad=0.4, w_pad=0.7)
for extension in ("png", "pdf"):
    fig.savefig(OUTPUT / f"rq1_r30_sample_reconstruction_picvae_moirai.{extension}",
                dpi=300, facecolor="white")
plt.close(fig)
print(f"Saved PIC-VAE/Moirai sample figure in {OUTPUT}")
