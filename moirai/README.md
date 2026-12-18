# Graph-conditioned Moirai baseline

This directory contains the bundled Uni2TS source and the PIC-VAE comparison adapter.
The source revision and file hashes are recorded in `uni2ts/source_manifest.json`.
Adapter code, tests, and dependency caches stay
under `moirai/`; experiment artifacts go under `outputs/`. Existing PIC-VAE
files are imported read-only for identical preprocessing and CRPS/persistence.

One pretrained **Moirai 1.x** module is fine-tuned jointly on all monitored
targets. Each task sees one preceding window of the target and its permitted
context channels, plus the current window of those context channels. The current
target is masked, including during normalization inside Moirai, and contributes
only supervision. Unrelated sensors and descendants are excluded from that task.
Only the current target contributes to the native likelihood loss.

Unmeasured deterministic nodes are omitted. Their direct measured inputs become
context for their children; expansion stops at observed nodes. For the default
graph, current contexts are:

| Target | Measured context |
| --- | --- |
| D | C, P |
| F | D |
| N | I, F |
| Y | I, F, H, E |

Current root measurements are trusted. A root explicitly included in the TOML's
`masked_reconstruction_nodes` can also be predicted using only its own preceding
window. M is never predicted or assigned a loss. Moirai uses variable IDs to
distinguish channels within a task, not learned physical sensor-name embeddings.

## Environment and checkout

The existing `uni2ts` conda environment works; the PIC-VAE environment need not
change. Run the commands below from the PIC-VAE repository root with that
environment active. Use `python -B` to avoid writing bytecode. The adapter also
selects its own cloned source ahead of any separately installed Uni2TS checkout.

The required native source, package metadata, and license are included under
`moirai/uni2ts/`. Its source files are unchanged. `check_checkout()` verifies
the recorded hashes rather than requiring the original repository's Git history.

Install Uni2TS in a dedicated environment when needed, following its
[pyproject.toml](uni2ts/pyproject.toml), plus pandas and matplotlib. Online logging
requires `wandb` in that environment (`python -m pip install wandb`) and an
authenticated W&B account. Do not install its older Torch/NumPy pins into the
PIC-VAE environment.

## Fine-tune, calibrate, evaluate

```bash
python -B -m moirai.train \
  --config moirai/moirai.toml \
  --output-dir outputs/moirai/graph_32s

python -B -m moirai.evaluate calibrate \
  --checkpoint outputs/moirai/graph_32s/checkpoint --device cuda:1

python -B -m moirai.evaluate evaluate \
  --checkpoint outputs/moirai/graph_32s/checkpoint --device cuda:1 --no-gate

python -B -m moirai.evaluate evaluate \
  --checkpoint outputs/moirai/graph_32s/checkpoint --device cuda:1 --gate
```

`moirai/moirai.toml` is the default configuration. Its graph, sensor mappings,
Hz, window length, stride, chunk indexing, data paths, and normalization match
PIC-VAE r30. It contains no PIC-VAE latent dimensions, KL weights, or curriculum.
The `[moirai]` table holds the pretrained model and fine-tuning settings; the
`[wandb]` table selects online logging. New training requires this dedicated
format; `--graph` remains an alias for `--config`. Earlier checkpoints containing
a PIC-VAE TOML remain loadable.

CLI arguments override the TOML without editing it. The effective values are
recorded in local `config.json`, the checkpoint, and W&B. For example,
`--epochs 30 --learning-rate 1e-6 --batch-size 16` changes fine-tuning settings.
The baseline supports non-overlapping windows with equal training and evaluation
strides. Time overrides are explicit:
`--sample-rate-hz 0.5 --window-seconds 64 --stride-seconds 64`.
Training chunk sampling can be overridden with `--chunk-length 16
--regular-chunk-stride 16 --transition-chunk-stride 1`. Chunk strides are in
windows. These settings change training chunk sampling; each conditional task
still uses one previous window as history.
Patch size defaults to the number of samples per window (`window_seconds * sample_rate_hz`),
giving one patch per window per channel. `--patch-size` overrides this explicitly.
The resolved size must be supported by the pretrained model; an unsupported
default fails rather than choosing another size. Native padding handles partial
patches when using an override. Moirai's automatic patch selection is excluded
so history remains exactly one window.

`--pretrained` also accepts a local directory containing the original pretrained
`config.json` and `model.safetensors`, avoiding a download. Fine-tuning uses
PIC-VAE's nominal training chunks and transition oversampling. All adjacent
window pairs in each chunk become conditional tasks. Regime boundaries are
required only for training chunk sampling; validation, calibration, and test
evaluation do not read the boundary CSV or require annotated run IDs. The best
checkpoint is selected by equal-channel CRPS divided by training channel standard deviations,
matching PIC-VAE's streaming checkpoint criterion. Training logs to `train.log`
and `history.csv` and prints Hz, samples/window, and stride.
The dedicated TOML uses 300 Monte Carlo samples and the 99th validation percentile;
`--num-samples` and `--threshold-percentile` override these settings.

Online W&B logging defaults to project **`moirai_rq1`** in your authenticated
account. Training logs NLL and validation standardized CRPS
each epoch, and records the best epoch and validation score. Calibration remains
a local step. Standalone evaluation resumes the checkpoint's original W&B run
with `resume="must"` and adds physical per-channel CRPS, RMSE, interval coverage
and width, plus anomaly counts. Keys under `test/gate_off/` and `test/gate_on/`
preserve both modes in one entry per trained model. Validation evaluations use
the equivalent `val/` prefixes. Model selection uses validation CRPS.

Test evaluation also uploads full-file plots automatically to **`01_streaming/`**
in the same run, for example `test_D_gate_off_reconstruction_files`. Each node's
table has a row per file and channel: ground truth in black, the predictive median
in blue, and blue 50%/90% intervals, all in original sensor units. Gate-on tables
use separate names. The first history window and any final partial window show
ground truth only. These plots reuse the saved evaluation traces; no extra model
pass or separate plotting command is needed for W&B.

Use `--wandb-project NAME` or `--wandb-entity NAME` to override the TOML. Explicit
`--no-wandb` disables logging for the entire trained model and its evaluators.
Otherwise connection/authentication failures propagate; there is no automatic
offline mode or creation of a replacement evaluation run. Training and testing
remain separate commands and can be chained to execute sequentially.

The checkpoint includes the full resolved configuration, original graph
contents, training normalization, and upstream revision. Evaluators load these
saved settings directly, without an external TOML or recomputing train statistics.
Calibration uses nominal validation data and measured parents/history, without
gating. Its full configuration and SHA-256 checkpoint binding prevent reuse with
different weights or settings. Existing output paths are rejected rather than
silently overwritten; choose a new `--output-dir` or evaluation `--output`.
Calibration format 2 uses PIC-VAE's exact scale-floor clamp order. Earlier
format-1 Moirai calibrations must be regenerated; model weights remain usable.

## Gate behavior and results

Both evaluation modes process the same targets in topological order and use
the same sampling schedule. Each channel's score is median window CRPS divided
by the Monte Carlo predictive population standard deviation, with PIC-VAE's
scale floor. Thresholds are per-channel nominal validation percentiles.

With `--gate`, any flagged channel replaces its node's entire current trajectory
with the conditional predictive mean immediately. The selected trajectory supplies
current context to downstream targets and history to the next window. Trusted
unmonitored measurements remain available. With `--no-gate` (the default), every
measurement is retained. `--persistence-windows 5` controls alerts independently
of this immediate gate. Fine-tuning and calibration are identical for both modes.

Results include physical CRPS, RMSE using the predictive median (as in PIC-VAE),
50%/90% interval coverage and width, flags,
alerts, and gate counts in `results.json`, plus one compressed `.npz` trace per
telemetry file. Each file's first window supplies history and is not scored;
remaining complete windows are scored exactly once. Persistence resets at file
boundaries. `--files` accepts selected logs or corrupted copies without changing
source telemetry. `--split` defaults to test.

This baseline has raw previous-window history and measurement-space gating;
PIC-VAE retains recurrent latent history and gates latent states. Report that
difference when interpreting comparisons.
Pretrained Moirai's native per-variable window scaling is retained. It can remove
absolute parent levels, so exposing the same sensor channels does not imply that
both architectures retain or use the same information internally.

## Full-file RQ1 plots and paper metrics

After evaluating the test split with `--no-gate`, run:

```bash
python -B -m moirai.plot_rq1 \
  --evaluation-dir outputs/moirai/graph_32s/test_gate_off
```

This reads saved results without loading a model or the source telemetry. It
creates `test_gate_off/plots/<run_id>/<node>_<channel>.png` (300 dpi) and `.pdf`
for every evaluated file and monitored channel. Each plot shows the full
resampled observation, predictive median, and central 50%/90% intervals, all in
original sensor units. The first window is shaded as history; any final partial
window is also shaded. Neither has predictions or contributes to metrics. This
uses the same preprocessing as PIC-VAE, including its resampling and edge trimming.
Use `--output-dir outputs/...` to choose a new destination; existing plot
directories are rejected. Evaluations made before full-file observations were
added must be rerun into a new evaluation directory.

`plots/rq1_metrics.csv` contains one row per target channel with columns
`node, channel, crps, rmse, coverage_50, width_50, coverage_90, width_90`, in the
same metric order as the paper's RQ1 table. CRPS, RMSE, and widths are in that
channel's original units; coverage is a fraction (0.9 means 90%). RMSE uses the
Monte Carlo predictive median. These are pooled test-sample metrics: each scored
sample has equal weight, so longer files contribute more. They are copied from
`results.json`, which also stores per-file metrics, scored/full sample counts,
split, checkpoint identity, and the complete training configuration.
The dedicated r30 graph calls engine speed `N`, matching the manuscript.

Each `.npz` stores `full_time_sec, full_observed` for the complete resampled file,
and `sample_indices, time_sec, observed, mean, median, lower50, upper50, lower90,
upper90, crps` for scored samples. Measurement/prediction arrays have shape
`[samples, target_channels]`, in `results.json["channels"]` order. No inverse
normalization is needed when reading them. Anomaly scores and flags are also
stored but are not used in the RQ1 CSV.

For comparison, use PIC-VAE's matching test files, scored timestamps, Hz, window
geometry, and Monte Carlo sample count (the current paper uses 300 for RQ1).
One run provides point estimates; it does not provide the paper's mean/std over
30 configurations. Compare it to the corresponding PIC-VAE configuration, or
explicitly report how multiple runs/configurations are aggregated.

## Verification

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest discover -s moirai/tests -v
```
