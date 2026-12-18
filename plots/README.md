Run from the repository root:

```bash
python paper_plots/plot_rq1_comparison.py
```

The script reads saved results and writes four figures (PNG and PDF) in
`paper_plots/rq1/`: `N_comparison`, `D_comparison`, `F_comparison`, and
`Y_comparison`. Each node's figure contains a 1×2 layout: RMSE on the left and
CRPS on the right. Running it again replaces these figures; it does not run
model inference.

Each box summarizes seven test-file scores for one fixed checkpoint. Boxes show
the IQR and median; whiskers extend to the furthest observations within 1.5 IQR
of the box. All file scores, including outliers, appear as dots. White diamonds
show the score pooled over all scored time samples: sample-weighted CRPS or the
square root of sample-weighted file MSE. File length affects the pooled score,
whereas each file contributes equally to the box. Spread reflects differences
between test trajectories, rather than training seeds or hyperparameters.

All models use the same seven files, 0.5 Hz sampling, non-overlapping 32-second
windows, 300 predictive samples, and 50,416 scored samples per node. Metrics
retain original sensor units. PIC-VAE uses r30 and temporal-only uses its paired
r30 counterpart. Moirai uses the validation-best 32-second configuration per
size: Small G13 (K=16), Base G5 (K=8), and Large G6 (K=8). PIC-VAE results use
the nominal teacher-forced predictor; Moirai results use gate-off evaluation.

For the RQ2 line plots:

```bash
python paper_plots/plot_rq2_detection.py
```

This reads the RQ2 table directly from `docs/PIC-VAE.tex` and saves four figures
as PNG and PDF in `paper_plots/rq2/`: `alpha95_tpr`, `alpha95_fpr`,
`alpha99_tpr`, and `alpha99_fpr`. Each figure has four anomaly panels in a 1×4
layout: zero replacement, Gaussian noise, +2 sigma, and -2 sigma. The horizontal
axis is persistence (1, 2, 5, and 10 windows); the vertical axis is rate (%).
Persistence settings are equally spaced categories, rather than a numeric
distance scale, to keep each panel compact. TPR figures measure 10×3.7 inches.
Each panel compares N (neon red), D (yellow), F (blue), and Y (green), with marker
shapes also identifying nodes. Each FPR figure adds a fifth panel for clean
controls, with the same neon node colors and marker shapes (N: circle,
D: square, F: upward triangle, Y: downward triangle). FPR figures measure
12.5×3.7 inches, preserving the same panel width. Clean TPR is undefined and
is not plotted. All 288 reported percentages are included across the four
figures. Rates are pooled over ten seeds and rounded to match the paper.
TPR axes span 50–101%; FPR axes span -0.12–6.2% to provide marker padding at zero.
Limits are shared across panels and alpha settings for each metric. Lines
connect evaluated settings; they do not represent additional measurements.

For the RQ4 gating ablation:

```bash
python paper_plots/plot_rq4_gating.py
```

This reads the three `paper_table.csv` files under
`outputs/rq4/r30_gate_ablation_20261022_145659/`, which supply the RQ4 table in
`docs/more_exp.tex`. Full-precision percentages pooled over ten seeds are used.
Four figures (PNG and PDF) are saved in `paper_plots/rq4/`: TPR and FPR for each
of alpha 95 and 99. Rows show nodes N, D, F, and Y in their RQ2 neon colors.
Columns show the four anomaly types, plus Clean for FPR. Each panel directly
compares the three policies: No gate (dotted triangles), Gate (solid circles),
and Oracle gate (dashed squares). The shared white legend identifies policies;
line colors identify nodes. Persistence settings are equally spaced categories
on the horizontal axis. Figures use a wide layout: 12.8×6.2 inches for TPR and
16×6.2 inches for FPR, with compact spacing between node rows. Coincident
policy curves can overlap.
All panels and alpha settings share limits per metric. TPR includes the full
0–100% range, with small marker padding. FPR uses the same limits as RQ2.
Oracle labels select propagated states; alert decisions still use the CRPS
detector, so oracle TPR need not reach 100% or exceed the other policies.

For the sampling-rate ablation:

```bash
python paper_plots/plot_hz_ablation.py
```

This reads the nine completed nominal `streaming_test_metrics.json` evaluations
listed in the script: five original runs from `outputs/hz_ablation_20261019_200130`
and four 1/2 Hz extensions from `outputs/ablation_extension_20261026_143933`.
Four node-specific figures (PNG and PDF) are saved in `paper_plots/hz_ablation/`,
each with RMSE on the left and CRPS on the right. Neon node colors match RQ1.
Solid circles show fixed d=8; dashed squares show fixed L/d=2 with latent
dimensions 2, 4, 8, 16, and 32 at 0.125, 0.25, 0.5, 1, and 2 Hz. Both curves
use the same 0.5 Hz reference. The Hz axis uses a base-2 logarithmic scale.

Points use the saved scores pooled over time samples across seven test files,
in physical sensor units. RMSE uses the predictive median. All runs use
non-overlapping 32-second windows, 300 predictive samples, seed 7, and
validation-selected epoch-500 checkpoints. These are single-training-seed
results; no uncertainty intervals are plotted. Changing sampling rate changes
the resampled observations being scored, so cross-rate differences do not
establish improved reconstruction of a common higher-frequency signal.
No training or inference is rerun. The current sampling-rate tables in
`docs/more_exp.tex` include only the original five configurations.

For the prediction-window-duration ablation:

```bash
python paper_plots/plot_prediction_length_ablation.py
```

This reads nine completed nominal `streaming_test_metrics.json` evaluations:
five original runs from `outputs/window_length_ablation_20261019_202011` and
four 8/128-second extensions from `outputs/ablation_extension_20261026_143933`.
Four node-specific figures (PNG and PDF) are saved in
`paper_plots/prediction_length_ablation/`, with the same styling and two-panel
RMSE/CRPS layout as the Hz ablation. The base-2 logarithmic horizontal axis
shows 8, 16, 32, 64, and 128 seconds. Solid circles show fixed d=8; dashed
squares show fixed L/d=2 with d=2, 4, 8, 16, and 32, respectively. Both curves
share the 32-second r30 reference.

Sampling rate stays at 0.5 Hz; stride equals window duration. Points use pooled
test scores in physical units and predictive-median RMSE. Each configuration
uses seed 7, 300 predictive samples, and a validation-selected epoch-500
checkpoint. The seven test files are shared, but scored timestamps differ with
initialization and trailing-window exclusions. Window duration also changes
available parent context, state-update spacing, and the physical duration of
eight-window training chunks; this is not an isolated forecast-horizon change.
No training or inference is rerun. The current window-duration tables in
`docs/more_exp.tex` contain only the original five configurations.

For the separate Moirai version of the r30 sample reconstruction:

```bash
python paper_plots/plot_rq1_moirai_sample.py
```

This saves `paper_plots/rq1/rq1_r30_sample_reconstruction_moirai` as PNG and PDF,
leaving the original PIC-VAE/temporal-only figure unchanged. It uses saved
gate-off predictions from the validation-best 32-second Moirai Small G13 run
(K=16, 300 predictive samples), with channels mapped by name. The test file is
`Telemetry Log_2026-05-08_09-01-15UTC_mk2-31.txt`, and the excerpt is exactly
1700–3700 elapsed seconds, matching `RQ1/export_test_plots.py`. The four panels
are N, D, F, and Y; observations are blue, the predictive median is orange,
and shading is the central 90% interval. It retains the original white
background. As in the original plotting code, vertical limits follow the
observations and predictive medians; interval bounds outside the frame are
clipped, as noted on the figure. No inference is rerun.

For the PIC-VAE and Moirai comparison on that same excerpt:

```bash
python paper_plots/plot_rq1_picvae_moirai_sample.py
```

This plots the observed signal (blue), PIC-VAE prediction (green), and Moirai
Small K=16 prediction (orange). All traces use the same test file and
1700–3700 second interval; predictive medians and 90% intervals use 300
samples. The PNG and PDF are saved as
`paper_plots/rq1/rq1_r30_sample_reconstruction_picvae_moirai`. The PIC-VAE
trace is cached under `outputs/paper_plots/rq1/` so rerunning the script does
not repeat inference.
