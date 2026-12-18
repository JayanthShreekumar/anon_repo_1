# RQ5: DAMADICS

All DAMADICS-specific code is here. The loader reads the original daily files
from `datasets/damadics/files`, selecting one actuator's six core channels.
The default is actuator 1; change `data.actuator` in `damadics.toml` to use 2 or 3.
Model classes and losses are shared with WR; both datasets use the same
numerical evaluation checks.

## Splits and configuration

`splits/train.txt`, `splits/val.txt`, and `splits/test.txt` list background-day
filenames. The four injection-day files are held separately in
`splits/anomaly.txt` for later anomaly-detection work. The four lists partition
all 25 days without copying or rewriting recordings:

| Split | Days | Recorded hours | Selection |
|---|---:|---:|---|
| train | 15 | 360 | Background days including November 18 for cold and near-closed operation |
| val | 3 | 72 | November 10, 15, and 16 |
| test | 3 | 72 | Last 3 days without scheduled factory injections |
| anomaly (reserved) | 4 | 96 | All documented factory injection days |

The balanced split swaps November 18 into training and November 10 into
validation. This evaluates generalization to held-out days. Existing runs retain
their own frozen split manifests.

All split memberships are explicit and editable. Train, validation, and nominal
test reject the four documented injection days, including injections on another
actuator. The dataset/dataloader factories load only these three nominal splits.
Use validation for model selection and nominal test for the final comparison.
These are candidate nominal recordings: natural faults and operating transients
have not been exhaustively annotated or removed. The reserved anomaly files
contain all seven bounded actuator-1 episodes, totaling 2,300 seconds (38 min
20 s); they are not part of current model selection or testing.

`damadics.toml` contains paths, actuator selection, graph, window/chunk geometry,
and model/training defaults. Its proposed reduced DAG uses six observed nodes
and deterministic `M_pos`, `M_flow` mediators. This assumes nominal air supply
and a closed bypass; mediator coordinates are not calibrated physical values.
The training entrypoint reuses PIC-VAE's model classes, batch losses, optimizer
steps, staged curriculum, and nominal predictive scorer. It supplies DAMADICS
data instead of the WR loader; no WR regime boundaries are needed.

## Training, validation, and testing

From the repository root:

```bash
python -B -m RQ5.train --config RQ5/damadics.toml --device cuda:0
```

This single command trains, validates, restores the checkpoint with the lowest
validation standardized CRPS in the final curriculum phase, then evaluates the
three nominal test files once. The default curriculum is 500 epochs. Model,
loss, curriculum, window, chunk, batch, plotting, and W&B settings are in
`damadics.toml`. Training state resets for each chunk; streaming evaluation
keeps state across batches and resets it at each file boundary. Neither gating
nor anomaly detection is enabled in this nominal pipeline. The four reserved
injection-day recordings are never loaded.

W&B logs online to project **`rq5_damadics`** by default. It records training and
validation losses, curriculum phases, parameter counts, streaming predictive
metrics, final test metrics, and per-file prediction plots in original units.
Ground truth is black and predictions are blue, with 90% intervals. The default
plot interval is 500 epochs; final test plots are always written when plotting
is enabled. Reconstruction and latent diagnostics use the `[wandb]` intervals.
Use `--run-name NAME`, `--wandb-mode offline`, or `--no-wandb` as needed.

Each run under `outputs/rq5/` saves:

- Resolved `graph.toml`, config JSON, frozen split manifests, and training-only
  normalization statistics; configuration and normalization are also embedded
  in every checkpoint.
- Last, best validation-loss, and best validation-CRPS checkpoints;
  `history.csv`, `selection.json`, and final chunk-loss metrics.

- `streaming_val/` and `streaming_test/` pooled and per-file CRPS, RMSE, coverage,
  and interval widths. Physical-unit metrics are reported per target (`X`, `F`);
  checkpoint selection uses training-standardized CRPS averaged over targets.
- Test `.npz` traces with observations, predictive medians, CRPS, intervals, and
  timestamps, plus per-file/channel PNG plots.

`checkpoint_last.pt` is saved immediately after training each epoch, before
validation. Numerical failures stop evaluation and identify the tensor, node,
file, and zero-based window index. A reduction overflow with finite inputs
reports the location of the largest prediction error explicitly.

The streaming scorer uses the existing PIC-VAE Monte Carlo procedure (300
samples by default) and predictive-median RMSE. The first window initializes
state and is not scored. With overlapping windows, only each window's new tail
is scored, so samples are counted once. Incomplete trailing windows are omitted.

Evaluate a saved checkpoint independently with:

```bash
python -B -m RQ5.evaluate \
  --checkpoint outputs/rq5/RUN/checkpoint_best_streaming_crps.pt \
  --split test --device cuda:0
```

This restores the saved graph, hyperparameters, normalization, and split lists;
it does not read the current source TOML or recompute training statistics.
`--split val` selects validation instead. An optional `--output-dir PATH` must
name a new directory; otherwise evaluation creates one under `outputs/rq5/`.
`--no-wandb` disables logging for this evaluation.

For brief checks, `training.max_train_batches` and `max_eval_batches` limit work;
zero means unlimited. The evaluation limit also applies to streaming batches
per file, and these results are marked `partial_evaluation`. Leave both at zero
for experiments.

## Recorded-fault anomaly detection (RQ2)

```bash
python -u -B -m RQ5.detect --device cuda:0
```

This evaluates the four reserved fault-day recordings using the validation-CRPS
checkpoint from `rq5_damadics_20261111_143125` (epoch 463). It restores that
checkpoint's full graph, 1 Hz sampling, 16 s window/stride, latent size, frozen
split lists, and training normalization. `--checkpoint PATH` selects another
RQ5 checkpoint. No training or artificial corruption is performed.

The nominal validation files calibrate the same RQ2 median normalized-CRPS
window scores. Test days then use the original PIC-VAE sequential per-node
gate: rejected observations route prior means to children and the next window.
State and alert streaks reset at each file boundary; the first window only
initializes state. Ground-truth labels never enter the gate.

Defaults match RQ2: **100 predictive samples**, percentiles **95, 99, 99.5**,
**10 sampling seeds (0--9)**, and persistence **1, 2, 5, 10 windows**. Override
these with `--num-samples`, `--threshold-percentiles`, `--seeds`, and
`--persistence-windows`. For example, `--seeds 0 --threshold-percentiles 99`
evaluates one reproducible sampling stream and percentile. The seeds repeat
the same recorded faults with different predictive draws; their variability
does not represent uncertainty across independent physical fault experiments.

`--initialization-windows N` accepts observation-informed states without gating
for the first N windows of each file (default 1). Prediction, scoring and alert
persistence start with the next window. Calibration stays unchanged; skipped
prior-noise draws are consumed so post-initialization MC samples stay aligned.
The saved metadata/decision arrays identify excluded windows, and plots shade
the initialization interval. Compare initialization settings on a common scored
suffix of each file.

A window is a **potential anomaly** if any sample anywhere in the full window
overlaps a documented actuator-1 fault interval `[start, end)`. As in RQ2,
ground truth and predictions both require **rho consecutive positive windows**:
only the rho-th and subsequent windows in a potential-anomaly run are true
anomalies. Earlier windows are negative, not retrospectively relabeled. The
ground-truth streak is independent of model decisions and resets at each file.
An episode that never reaches rho contributes no true-anomaly windows and is
excluded from the episode-detection denominator. For example, a 100 s episode
at a 16 s stride cannot reach rho=10. For overlapping geometry, model scores
still use only the newly arrived tail, while potential labels use the full window.

Results report `X`, `F`, and `actuator`. The actuator alert is the OR of the
**already persistent per-node alerts**, not persistence applied to the raw OR.
Rows cover all faults together, f16/f17/f18 separately, and background (`clean`).
Type-specific TPR uses that fault type after applying rho; FPR uses windows
with no persistent actuator-1 ground-truth anomaly at that rho. Other persistent
fault types are excluded from the negative class. Nonpersistent fault prefixes
and short episodes are negative, matching RQ2's window-level counting.
`clean` summarizes this ground-truth-negative class in the same four recordings;
it is not a separate nominal-file rollout. These annotations
support actuator-level detection, not sensor-specific fault localization.
The actuator OR can have a higher FPR than either node's calibrated marginal
rate, so its FPR is measured and reported directly.

Online W&B logging uses the separate project **`rq5_damadics_anomaly`**. Results
under `outputs/rq5_anomaly/` include:

- `calibrations.json` and individual percentile files, with full checkpoint and
  scoring identity, validation counts, and thresholds.
- RQ2-style `persistence_seed_rows.json`, `persistence_aggregate.json`, and a wide
  `paper_table.csv` with TPR/FPR by node, fault type, percentile, and persistence.
- `per_file_metrics.csv` and `episode_detections.json`/CSV, including detection
  sensitivity across episodes eligible at each requested persistence.
- `window_decisions/` arrays for every percentile/seed/file, with raw gate
  decisions, `potential_fault_label`, `true_fault_labels_rhoN` (columns `all`,
  `f16`, `f17`, `f18`), and persistent node/actuator alerts. Row zero is
  initialization and is excluded from all rates.
- `plots/pPERCENTILE/` first-seed prediction/score traces and PNG plots for each
  file and target. Ground truth is black, predictions blue, 90% intervals are
  shaded, and red shading marks documented fault intervals.

W&B tables use `persistence_anomaly_results`, `paper_table`,
`per_file_anomaly_results`, `episode_detections`, and
`01_streaming/anomaly_X_gated_reconstruction_files_pPERCENTILE` (also `F`).
Pooled rates are also in run summaries. Use `--wandb-project NAME`,
`--wandb-mode offline`, `--no-wandb`, or `--no-plots` as needed.
`--max-windows N` caps **both** calibration and fault-day streams for a bounded
debug check. Such outputs are explicitly marked `partial_evaluation` and are
unsuitable for reporting experimental results. Zero (the default) streams
every complete window of every file.

## Dataset usage

From the repository root:

```bash
python -B -m RQ5.data --config RQ5/damadics.toml
```

This loads/validates the splits and prints shapes and training statistics; it
does not train or connect to W&B.

```python
from RQ5.data import make_damadics_datasets, make_damadics_dataloaders

datasets = make_damadics_datasets("RQ5/damadics.toml")
train_item = datasets["train"][0]  # x: [chunk_length, 6, window_samples]
test_item = datasets["test"][0]    # x: [6, window_samples]

loaders = make_damadics_dataloaders("RQ5/damadics.toml")
batch = next(iter(loaders["train"]))  # x: [batch_size, chunk_length, 6, window_samples]
```

Use either factory; each creates its own dataset instances. The six channels
follow graph topological order, normally `CV, P1, P2, T, X, F`. Deterministic
nodes have no data channels. Native sampling is 1 Hz; the loader asserts this
instead of silently resampling. Window duration and stride must be whole
seconds, with stride no larger than the window.

Training returns `K` consecutive windows from one file. Validation/test return
individual chronological windows, preserving full-file state continuity for
the evaluator. Reset state when `run_id` changes. The first window initializes
state. Trailing incomplete windows/chunks are omitted; files are never joined.
Normalization uses each raw training sample once, independently of overlapping
windows. Validation/test reuse these statistics. Missing data, invalid time
grids, and zero normalization scales fail assertions; values are not repaired.
`regime` is always zero for compatibility; regime conditioning is disabled.

## Fault metadata

`faults.csv` transcribes Tables 3–5 of the official data description:
https://iair.mchtr.pw.edu.pl/content/download/161/809/file/damadics-lublin-data-description.zip

The dataset returns `fault_code` and `event_id` for each sample and `fault_label`
for each window, alongside `x`, `regime`, `center_sec`, `delta_t_sec`,
`sample_indices`, `time_sec`, `run_id`, `split`, and `actuator`.

- `fault_code`: 0 outside documented interventions, or 16/17/18/19 inside one.
- `event_id`: original report item number, or 0 outside an annotated episode.
- `fault_label`: potential label, 1 if any sample in the window has a documented
  fault; 0 if none. Anomaly evaluation applies persistence to obtain true labels.
- Unknown values are -1: actuator 2 event 13 has a known onset but no end, so
  its remaining daily tail is censored. Any window touching that tail is -1.

Intervals are half-open `[start_s, end_s)`. Event 3 uses the master-index end
58,930 s; its figure caption contains a typo. Faults label an actuator's
intervention, not every sensor as corrupt. In actuator 2 f19 cases the logged
flow remains healthy; corruption is in controller feedback. No sensor-specific
oracle mask is invented. A zero annotation is not proof of physical health.
