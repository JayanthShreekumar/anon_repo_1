# Paper plots

White-background PNG and PDF figures. The RQ1 comparison
uses the manuscript table's fixed checkpoints as described below; other figures
use the same data, dimensions, limits, and subplot arrangements as the slide plots. Figures
usually contain only plots and tick labels: titles, axis labels, legends, panel
annotations, and explanatory text are omitted. Combined figures use shared
vertical metric labels; the ablation figures also label their horizontal axes.

Node colors are muted for readability on white:

| Node | Color | Hex |
| --- | --- | --- |
| N | Red | `#B33F46` |
| D | Golden yellow | `#E6C200` |
| F | Blue | `#3568A6` |
| Y | Green | `#337A4F` |

Ticks and grids use dark colors. Box medians are dark gray. The reconstruction
figures retain their existing blue/orange/green colors and white background.

Run any `plot_*.py` script here from the repository root to regenerate its
figures, for example:

```bash
python plots/paper_plots/plot_rq1_comparison.py
```

The RQ1 comparison saves `rq1/{N,D,F,Y}_comparison` as PNG and PDF, with
RMSE on the left and CRPS on the right. It uses the three fixed checkpoints
reported in parentheses in `tab:rq1-sensor-metrics` in `latex/TNNLS.tex`:
PIC-VAE r30, its temporal-only r30 counterpart, and Moirai 1.1-R Small G4
(32-second windows, K=8). The Moirai checkpoint comes from `selected_source`
in `outputs/paper_plots/rq1/moirai_16_32_aggregate.json`.
All models use the same seven test files, 0.5 Hz sampling, non-overlapping
32-second windows, 300 predictive samples, and 50,416 scored samples per sensor.

Each dot is one test file's score. Boxes show the IQR and median across the
seven equally weighted files; whiskers extend to the furthest points within
1.5 IQR, and all outliers remain visible as dots. White diamonds show the
test score pooled over all scored time samples, matching the table's
parenthesized values. CRPS is sample-weighted across files; pooled RMSE is
the square root of sample-weighted file MSE. File length affects the diamond,
while each file contributes equally to the box. Spread describes differences
between test trajectories for one fixed checkpoint, rather than configurations.
All runs use seed 7. PIC-VAE uses nominal teacher-forced predictor results;
Moirai uses gate-off results. Exact source paths and summary statistics are saved
in `outputs/paper_plots/rq1/comparison_sources.json`; each plotted value is saved
in `outputs/paper_plots/rq1/comparison_test_files.csv`.

The node-specific canvases are 12 by 2.7 inches, 40% shorter than the original. Linear vertical
limits follow the full data range with 8% padding and fewer tick labels;
they need not start at zero. All outliers remain visible.

The same script saves `rq1/rq1_boxplots` as PNG and PDF for the manuscript.
This 10 by 4.8 inch figure has two rows and four columns: RMSE occupies the
left 2x2 block and CRPS the right 2x2 block, with N/D above F/Y in each.
Model labels appear beneath the bottom row, once per column, and apply to
both rows: PIC-VAE, Temporal only, and Moirai Small. The caption expands the
short labels. Node-specific exports omit model labels.
The figure uses exactly the same seven file scores and pooled diamonds.

The additional `plot_rq1_three_model_sample.py` script saves
`rq1/rq1_r30_sample_reconstruction_2_moirai_small_k8` as PNG and PDF. It matches
the N-left/Y-right layout of `docs/older/rq1_r30_sample_reconstruction_2.png`
on the same May 8 test file and 1700–3700 s interval. Black is observed, green
is PIC-VAE, red is temporal-only, and blue is Moirai Small K=8 (32-second
windows, gate off). Shading shows central 90% predictive intervals; axes
follow observations and medians, so some interval bounds extend outside the
frame. The script reads saved traces without rerunning inference.

The sampling-rate script saves one combined figure as
`hz_ablation/hz_ablation_combined.png` and `.pdf`:

```bash
python plots/paper_plots/plot_hz_ablation.py
```

The layout is 2 rows by 4 columns: RMSE occupies the left 2x2 block and CRPS
the right 2x2 block, with N/D above F/Y in each block and a faint gray dotted
divider between metrics. Each block has one shared vertical metric label.
Solid circles show fixed d=8; dotted hollow squares
show fixed L/d=2. All nine configurations use the same saved pooled scores as
the original per-node exports. `hz_ablation/hz_ablation_combined.tex` provides
a two-column LaTeX figure with a caption whose node names match the plot colors;
its image path assumes the main document is compiled from `latex/`.

The window-length script uses the same layout, colors, and line styles:

```bash
python plots/paper_plots/plot_prediction_length_ablation.py
```

It saves `prediction_length_ablation/prediction_length_ablation_combined` as
PNG and PDF, with a matching `.tex` figure and color-matched caption.
The horizontal axis shows 8, 16, 32, 64, and 128 seconds on a base-2 logarithmic
scale. Sampling rate remains 0.5 Hz, stride equals window duration, and training
chunks contain eight windows. Both ablation scripts share `_ablation_plot.py`
to keep their formatting consistent and read saved metrics without inference.

The RQ4 script saves `rq4/rq4_gating_tpr_vs_persistence` and
`rq4/rq4_gating_fpr_vs_persistence` as PNG and PDF:

```bash
python plots/paper_plots/plot_rq4_gating.py
```

Both figures are also saved under `outputs/paper_plots/rq4/` in both formats.
Each figure contains one compact 4x4 grid with tightly cropped outer margins.
Both grids use node columns N/D/F/Y
and anomaly rows zero replacement,
Gaussian noise (3 sigma), positive bias (+2 sigma), and negative bias (-2 sigma).
Every panel uses the actual rho values 1/2/5/10 on a linear horizontal axis;
the vertical axis is TPR (%) or FPR (%) in the corresponding figure.
TPR ranges are shared within each node column, with tighter ranges for N and Y
to reveal their small differences. Every FPR panel uses the same 0–6% scale.
Muted red is no gate, blue is oracle gate, and green is our gating. Dashed lines
use alpha=95 and solid lines alpha=99. Triangles, squares, and circles identify
no gate, oracle gate, and our gating, respectively. Each figure has one shared legend.
Clean-control cases are omitted. The figure uses the full-precision CSVs from
`outputs/rq4/r30_gate_ablation_20261022_145659`, with all 384 points checked
against the original pooled counts across ten seeds. The exact points and
source hashes are saved as `gating_persistence_points.csv` and
`gating_persistence_sources.json` under `outputs/paper_plots/rq4/`.
Earlier exports remain available but are not regenerated by this script.
