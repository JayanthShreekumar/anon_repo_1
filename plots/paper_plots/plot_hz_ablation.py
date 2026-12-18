"""Combine sampling-rate RMSE (left) and CRPS (right) in eight panels."""

import json
from pathlib import Path

from _ablation_plot import plot_ablation


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "plots/paper_plots/hz_ablation"
BASE = ROOT / "outputs/hz_ablation_20261019_200130/runs"
EXTENSION = ROOT / "outputs/ablation_extension_20261026_143933/runs"
RUNS = {
    (0.125, 8): BASE / "hz_ablation_0p125hz_d8_w32_seed7_20261019_160438",
    (0.125, 2): BASE / "hz_ablation_0p125hz_d2_w32_seed7_20261019_160438",
    (0.25, 8): BASE / "hz_ablation_0p25hz_d8_w32_seed7_20261019_160438",
    (0.25, 4): BASE / "hz_ablation_0p25hz_d4_w32_seed7_20261019_160438",
    (0.5, 8): BASE / "hz_ablation_0p5hz_d8_w32_seed7_20261019_160438",
    (1, 8): EXTENSION / "hz_ablation_1hz_w32s_d8_seed7_20261026_110859",
    (1, 16): EXTENSION / "hz_ablation_1hz_w32s_d16_seed7_20261026_104047",
    (2, 8): EXTENSION / "hz_ablation_2hz_w32s_d8_seed7_20261026_110811",
    (2, 32): EXTENSION / "hz_ablation_2hz_w32s_d32_seed7_20261026_104047",
}
RATES = [0.125, 0.25, 0.5, 1, 2]
results = {key: json.loads((path / "streaming_test_metrics.json").read_text())
           for key, path in RUNS.items()}
plot_ablation(results, RATES, [int(16 * rate) for rate in RATES],
              "Sampling rate (Hz)", OUTPUT / "hz_ablation_combined")

print(f"Saved combined sampling-rate figure (8 panels, 9 configurations) in {OUTPUT}")
