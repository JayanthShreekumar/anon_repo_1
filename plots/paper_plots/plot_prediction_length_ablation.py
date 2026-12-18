"""Combine window-length RMSE (left) and CRPS (right) in eight panels."""

import json
from pathlib import Path

from _ablation_plot import plot_ablation


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "plots/paper_plots/prediction_length_ablation"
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
WINDOWS = [8, 16, 32, 64, 128]
results = {key: json.loads((path / "streaming_test_metrics.json").read_text())
           for key, path in RUNS.items()}
plot_ablation(results, WINDOWS, [window // 4 for window in WINDOWS],
              "Window length (s)", OUTPUT / "prediction_length_ablation_combined")

print(f"Saved combined window-length figure (8 panels, 9 configurations) in {OUTPUT}")
