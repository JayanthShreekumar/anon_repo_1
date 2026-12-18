# Real-time gated state monitor

Run a checkpoint with recorded graph configuration from the repository root:

```bash
python frontend/app.py --checkpoint outputs/experiments/RUN/checkpoint_best_streaming_crps.pt
```

Then open `http://127.0.0.1:8765`. The training TOML is selected from the checkpoint
and verified in full. Each new playback uses this loaded model. Use `--device cpu`
when a GPU is not available. The archived r30 checkpoint predates recorded graph
configuration and is rejected by strict validation.

The shared model's validation thresholds are read from
`outputs/frontend/r30_calibrations.json` after calibration. On a fresh clone,
select each desired $\alpha$ and click **Calibrate val** once before playback;
later sessions reuse the saved thresholds. The model uses the same 100 predictive
draws as RQ2. A different calibration file can be supplied with
`--threshold-file`.

Choose $\alpha$ and persistence $\rho\in\{1,2,5,10\}$ before or during playback.
Changing $\alpha$ applies its saved thresholds to the next window and resets
detection persistence counters. Changing $\rho$ immediately reevaluates the current
window's alert and injection eligibility using their existing counts. Earlier
windows keep their original results. A change made during inference waits for that window to finish; playback
then continues automatically. **Start / restart** replays the whole file under
the selected initial settings.

The gate acts immediately on every raw window decision; $\rho$ controls when
consecutive decisions become a displayed alert.

Use **Inject into node** and **Anomaly type** to enable simulation. The four
perturbations reuse RQ2: zero, additive Gaussian noise with standard deviation
$3\sigma$, and positive/negative bias of $2\sigma$. Here $\sigma$ is the validation
standard deviation for that channel and operating regime, loaded from
`model_weights/regime_channel_statistics.json` (override with `--stats-file`).
The first window stays clean to initialize state. Injection occurs before model
inference and CRPS scoring; validation calibration stays clean.

- **Independent windows:** the probability is a fresh chance of injection for
  each incoming window. It is an expected fraction, not an exact percentage.
- **Sustained episodes:** the probability is the chance to start an episode
  when idle. **Episode windows** specifies its duration. The corruption scale
  stays fixed at the starting regime, as in RQ2. Episodes can be adjacent and
  then count as one continuous injection streak.

All injection controls apply to the next window without recalibration or a
restart. Changing an injection setting cancels the remaining active episode;
the new settings govern the next window. Past samples, model state, and
consecutive-window evidence are retained. Switching nodes resets the previous
node's injection streak when its next clean window arrives. Restarting the same
file with the same settings and changes at the same windows reproduces its
injections. Injection scheduling, corruption noise, and predictive sampling use
separate random generators.

Both plots shade the selected node's windows **green for TP**, **red for FN**,
and **yellow for FP**, leaving TN unshaded. These colors use RQ2's persistence
labels: ground truth becomes positive only at the $\rho$-th consecutive window
whose values actually changed. The first $\rho-1$ windows and shorter runs are
not eligible anomalies. Detection separately requires $\rho$ consecutive gate
flags. A thin orange strip marks every effectively injected window, including
those still below $\rho$; the sidebar shows both consecutive counts. Clean-data
alerts are yellow. Labels assume the original test data are normal.
If a perturbation has no effect (for example, zeroing an already-zero signal or
adding bias when $\sigma=0$), it does not count as an injection; the sidebar shows
**no effect**. RPM and fuel rate have zero validation variance in the taxi regimes.

The reconstruction plot includes a faint dashed original signal. For overlapping
windows, injection affects only newly arriving samples; their corrupted values
remain fixed when reused as context. Colors and strips cover the scored new
tail to avoid overwriting earlier outcomes. For the reported model's
non-overlapping windows, this is the entire window. Only the selected injection
node's input channels change; predictions for other nodes can still respond
through model context.

Changing $\alpha$ does not erase actual injection history, so an ongoing anomaly
can appear as missed while the detector rebuilds its persistence count under
the new threshold. Changing $\rho$ updates both labels for the current window.

The lower plot shows each window's median normalized CRPS as a step trace and
the node's calibrated threshold as a dashed red line, retaining its history as
$\alpha$ changes. Both plots mark the initial settings and subsequent changes
with labeled vertical lines: green for $\alpha$, blue for $\rho$. Changes are
marked at the live position even when the slider was inspecting earlier data.
The sidebar shows live settings separately from the selected sample's scores
and thresholds. It also retains raw CRPS for the selected sample.

The first window initializes causal state. Each later playback tick evaluates
exactly one chronological window, visits monitored nodes in graph order, and
carries the selected state into the next step. Pausing playback also pauses
model inference.

If no compatible calibration exists, select an $\alpha$ and click **Calibrate
val**. The new calibration is written to the selected threshold file.
