# RQ4: gate ablation using the RQ2 protocol

This repeats the paper's RQ2 persistent-anomaly experiment under three inference
policies. No training is performed; all modes use the same checkpoint.

| Policy | State propagated at each monitored node/window |
| --- | --- |
| `gate` | Original RQ2 evaluator: prior mean on a CRPS threshold crossing, otherwise measurement-informed state |
| `no_gate` | Always the measurement-informed state |
| `oracle_gate` | Prior mean exactly on effectively corrupted node-windows, otherwise measurement-informed state |

Each policy calls `RQ2.persistent_anomalies.run_persistence_experiment` directly.
This preserves RQ2's sorted files, single-sensor scenarios, all four corruption
types, clean control, random seeds, episode schedules, predictive random streams,
persistence labels, episode eligibility and count aggregation. Gaussian noise is
drawn once per requested window, in the same order as RQ2. There is no additional
requirement for a clean final recovery window.

The standard `gate` policy calls the original evaluator without changing its
transition or scoring code. The two alternatives change state selection only.
All modes report CRPS-based detections and persistence alerts. Oracle labels
control state propagation only; they do not replace predictions with perfect
detection labels. Selected states supply children and the next window's history;
deterministic M is recomputed from selected parents.

## Run

From the repository root, in the PIC-VAE (`vae-scm`) environment:

```bash
python -B -m RQ4.run \
  --checkpoint outputs/PATH_TO_RUN/checkpoint_best_streaming_crps.pt \
  --device cuda:0 \
  --output-dir outputs/rq4/r30_gate_ablation
```

Every invocation runs the complete experiment. Defaults match the paper's RQ2
batch: 100 predictive samples, seeds 0–9, five episodes per file, percentiles
95/99 and persistence 1/2/5/10. Each episode lasts 2–15 windows and window zero
initializes history. Each monitored sensor is corrupted separately with `zero`,
`gaussian`, `positive_bias` and `negative_bias`. Physical corruptions and
episode-start regime scales come directly from RQ2.

Optional overrides are `--seeds`, `--episodes-per-file`, `--num-samples` and
`--threshold-percentiles`. The checkpoint supplies the complete graph, model,
Hz, window/stride geometry and normalization. An optional `--config` must match
the checkpoint. `--stats` defaults to
`outputs/val_based/regime_channel_statistics.json`; its sampling rate, source
paths and validation files must match the model. Exact RQ2 reproduction also
requires the same checkpoint weights, corruption statistics and evaluation
settings used for that RQ2 run.

Online W&B logging defaults to `rq4_wr_icm_flow_new_graph` in your authenticated
account. Each policy gets its own paper table and full RQ2
aggregate table in the same W&B run. `--no-wandb` keeps results local.
`--wandb-project` and `--wandb-entity` override the destination. Artifacts must
use a fresh directory under `outputs/`.

## Results

- `config.json`, `calibrations.json`, `persistence_schedules.json`: model and
  experiment settings, validation thresholds and shared per-seed schedules.
- `<policy>/persistence_seed_rows.json`, `<policy>/persistence_aggregate.json`:
  the same count and rate schema as RQ2, including cross-sensor results and EDR.
- `<policy>/paper_table.csv`: the paper's per-node/type rows with TPR/FPR (%)
  columns for each percentile and persistence. These use pooled counts across
  seeds. Clean rows have undefined TPR, represented by an empty CSV field.

For a matching RQ2 run, compare its `persistence_aggregate.json` against
`gate/persistence_aggregate.json`. The no-gate and oracle-gate tables use exactly
the same corrupted inputs and scoring rules. All experiment changes are confined
to `RQ4/`; PIC-VAE and RQ2 source code are imported without modification.
