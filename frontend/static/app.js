/*
 * Browser controller for stateful masked-reconstruction simulation.
 *
 * The backend returns one complete rolling window per /api/step request. This
 * file maps each row of that response back to its file-global physical sample
 * index and maintains two intentionally different reconstruction histories:
 *
 *   latest full window:
 *     Every new overlapping window replaces earlier displayed predictions.
 *     This is retrospective reconstruction and can visually repaint history.
 *
 *   online tail:
 *     A prediction is stored only when a sample first enters the new tail.
 *     Past values are immutable, matching what was available online.
 *
 * CRPS and persistence displays always use the online-tail rule, regardless of
 * the selected signal view. Playback requests one future model
 * step at a time; it never downloads a precomputed test result.
 */

// Cache DOM elements once. The short keys keep plotting/update code readable
// without repeatedly searching the document.
const $ = id => document.getElementById(id);

const ui = {
  file: $("fileSelect"),
  target: $("targetSelect"),
  signalView: $("signalView"),
  alpha: $("alphaSelect"),
  rho: $("rhoSelect"),
  injectionNode: $("injectionNode"),
  injectionType: $("injectionType"),
  injectionMode: $("injectionMode"),
  injectionProbability: $("injectionProbability"),
  injectionDuration: $("injectionDuration"),
  injectionProbabilityLabel: $("injectionProbabilityLabel"),
  injectionHint: $("injectionHint"),
  playback: $("playbackSelect"),
  calibrate: $("calibrateButton"),
  evaluate: $("evaluateButton"),
  play: $("playButton"),
  slider: $("frameSlider"),
  frame: $("frameText"),
  model: $("modelLine"),
  calibration: $("calibrationState"),
  status: $("statusText"),
  activeSettings: $("activeSettings"),
  observed: $("observedValue"),
  median: $("medianValue"),
  crps: $("crpsValue"),
  threshold: $("thresholdValue"),
  persistence: $("persistenceValue"),
  anomaly: $("anomalyValue"),
  injected: $("injectionValue"),
  signalCanvas: $("signalPlot"),
  crpsCanvas: $("crpsPlot"),
};

// serverStatus is static model/config metadata from /api/status.
// result is the active session plus browser-side arrays indexed by physical
// sample number. frame is the sample currently selected by the slider, whereas
// result.live_end_sample is the newest sample received from model inference.
let serverStatus = null;
let result = null;
let frame = -1;

// Playback uses recursive setTimeout instead of setInterval so inference time
// can be subtracted from the next delay and two /api/step calls cannot overlap.
let timer = null;
let playing = false;
let stepInFlight = false;
let stepPromise = null;
let settingsInFlight = false;
let busy = false;

function setBusy(isBusy, message) {
  // Long validation calibration and session startup disable controls whose
  // values define the protocol. Signal target/view remain usable for inspection.
  busy = isBusy;
  if (message) ui.status.textContent = message;
  syncThresholdControls();
}

function syncThresholdControls() {
  ui.alpha.disabled = busy || settingsInFlight;
  ui.rho.disabled = busy || settingsInFlight;
  ui.calibrate.disabled = busy || stepInFlight || settingsInFlight;
  ui.evaluate.disabled = busy || stepInFlight || settingsInFlight;
  ui.file.disabled = busy || stepInFlight || settingsInFlight;
  for (const control of injectionControls()) control.disabled = busy || settingsInFlight;
  ui.injectionDuration.disabled ||= ui.injectionMode.value !== "episodes";
  const episodes = ui.injectionMode.value === "episodes";
  ui.injectionProbabilityLabel.textContent = episodes
    ? "Start probability when idle" : "Probability per window";
  ui.injectionHint.textContent = episodes
    ? "Chance to start an episode, not time injected. Changes end the active episode; new settings apply next window."
    : "Independent chance per incoming window, not an exact time fraction. Changes apply next window.";
}

function injectionControls() {
  return [ui.injectionNode, ui.injectionType, ui.injectionMode,
    ui.injectionProbability, ui.injectionDuration];
}

function selectedInjection() {
  return {
    node: ui.injectionNode.value,
    anomaly_type: ui.injectionType.value,
    probability: Number(ui.injectionProbability.value),
    mode: ui.injectionMode.value,
    duration: Number(ui.injectionDuration.value),
  };
}

function showInjection(settings) {
  ui.injectionNode.value = settings.node;
  ui.injectionType.value = settings.anomaly_type;
  ui.injectionProbability.value = String(settings.probability);
  ui.injectionMode.value = settings.mode;
  ui.injectionDuration.value = String(settings.duration);
}

async function request(path, options = {}) {
  // All API failures use JSON {error: ...}; convert that into a rejected promise
  // so callers can show the backend's exact validation message.
  const response = await fetch(path, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || `Request failed: ${response.status}`);
  return body;
}

async function loadStatus() {
  // Populate file/target choices only after the server has loaded the graph and
  // checkpoint. This prevents the browser from hard-coding channel names.
  serverStatus = await request("/api/status");
  ui.file.innerHTML = serverStatus.files
    .map(name => `<option value="${escapeHtml(name)}">${escapeHtml(name)}</option>`)
    .join("");
  ui.target.innerHTML = serverStatus.targets
    .map((name, index) => {
      const node = serverStatus.target_nodes[index];
      return `<option value="${index}">${escapeHtml(`${node} · ${name}`)}</option>`;
    })
    .join("");
  ui.alpha.innerHTML = serverStatus.alpha_percentile_options
    .map(value => `<option value="${value}">${formatAlpha(value)}</option>`)
    .join("");
  ui.alpha.value = String(serverStatus.crps_percentile);
  ui.rho.innerHTML = serverStatus.rho_options
    .map(value => `<option value="${value}">${value} window${value === 1 ? "" : "s"}</option>`)
    .join("");
  ui.rho.value = String(serverStatus.default_persistence_windows);
  ui.injectionNode.innerHTML = [...new Set(serverStatus.target_nodes)]
    .map(node => `<option value="${escapeHtml(node)}">${escapeHtml(node)}</option>`).join("");
  showInjection(serverStatus.injection);
  ui.model.textContent = `${shortPath(serverStatus.checkpoint)} | ${serverStatus.num_samples} draws`;
  updateCalibrationState();
  syncThresholdControls();
  ui.status.textContent = statusDescription();
  resizeCanvases();
}

function updateCalibrationState() {
  // "ready" means compatible with the current checkpoint, stride, percentile,
  // sample count, and scoring semantics; the server rejects stale JSON files.
  const percentile = Number(ui.alpha.value);
  const ready = serverStatus.available_alpha_percentiles.includes(percentile);
  ui.calibration.textContent = ready
    ? `α = ${formatAlpha(percentile)} ready`
    : `α = ${formatAlpha(percentile)} needs calibration`;
  ui.calibration.classList.toggle("ready", ready);
}

function statusDescription() {
  const percentile = Number(ui.alpha.value);
  const thresholds = serverStatus.window_gate_thresholds_by_alpha[String(percentile)];
  const gateThresholdText = thresholds
    ? Object.entries(thresholds)
        .map(([name, value]) => `${name}=${Number(value).toFixed(4)}`)
        .join(", ")
    : "not calibrated";
  return [
    `α=${formatAlpha(percentile)} median normalized-CRPS thresholds: ${gateThresholdText}`,
    `Streaming update: ${serverStatus.streaming_stride_seconds.toFixed(2)} s`,
    `Context window: ${serverStatus.window_seconds.toFixed(2)} s`,
    `Training transition: ${serverStatus.training_window_stride_seconds.toFixed(2)} s`,
    `Selected persistence ρ: ${ui.rho.value} windows`,
  ].join("\n");
}

async function calibrate() {
  // Calibration is an explicit command because it evaluates every validation
  // flight and can take substantially longer than one live test step.
  await closeSimulation();
  setBusy(
    true,
    "Calibrating on validation files with rolling windows. Only each window's newly arrived tail contributes to the threshold.",
  );
  try {
    const percentile = Number(ui.alpha.value);
    const calibration = await request("/api/calibrate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ percentile }),
    });
    serverStatus.calibrated = true;
    serverStatus.window_gate_thresholds = calibration.window_gate_thresholds;
    serverStatus.window_gate_thresholds_by_alpha[String(calibration.percentile)] =
      calibration.window_gate_thresholds;
    if (!serverStatus.available_alpha_percentiles.includes(calibration.percentile)) {
      serverStatus.available_alpha_percentiles.push(calibration.percentile);
      serverStatus.available_alpha_percentiles.sort((a, b) => a - b);
    }
    serverStatus.crps_percentile = calibration.percentile;
    ui.alpha.value = String(calibration.percentile);
    updateCalibrationState();
    ui.status.textContent = `Validation calibration complete.\n${statusDescription()}`;
  } catch (error) {
    ui.status.textContent = error.message;
  } finally {
    setBusy(false);
  }
}

function makeResult(session) {
  /*
   * Allocate arrays by file-global sample index rather than model-step index.
   *
   * With a 32-sample window and stride 4, model step 1 covers indices 4..35
   * and step 2 covers 8..39. Global arrays allow both responses to address the
   * same physical indices directly and avoid duplicating observed timestamps.
   * Unavailable/unscored positions remain null and are skipped by plotting.
   */
  const length = session.total_file_samples;
  const intervals = Object.fromEntries(
    session.interval_levels.map(level => [
      String(level),
      { lower: Array(length).fill(null), upper: Array(length).fill(null) },
    ]),
  );
  return {
    ...session,
    done: false,
    processed_steps: 0,
    live_end_sample: -1,
    scored_samples: 0,
    time_sec: Array(length).fill(null),
    observed: Array(length).fill(null),
    clean_observed: Array(length).fill(null),
    injected: Array(length).fill(null),
    injection_attempted: Array(length).fill(null),
    eligible_anomaly: Array(length).fill(null),
    injection_run_length: Array(length).fill(null),
    // ``median``/``intervals`` hold the newest complete rolling-window
    // reconstruction. They are retained as a diagnostic view because this was
    // the original plotting behavior.
    median: Array(length).fill(null),
    // ``onlineMedian``/``onlineIntervals`` are immutable after a sample first
    // enters a newly arrived tail. This is the temporally honest real-time view.
    onlineMedian: Array(length).fill(null),
    crps: Array(length).fill(null),
    window_gate_score: Array(length).fill(null),
    gate_anomaly: Array(length).fill(null),
    persistent_anomaly: Array(length).fill(null),
    persistence_run_length: Array(length).fill(null),
    window_decisions: [],
    settings_at_sample: Array(length).fill(null),
    settings_changes: [{
      sample: -0.5,
      changed: ["alpha", "rho"],
      alpha_percentile: session.alpha_percentile,
      persistence_required_windows: session.persistence_required_windows,
      window_gate_thresholds: { ...session.window_gate_thresholds },
    }],
    intervals,
    onlineIntervals: Object.fromEntries(
      session.interval_levels.map(level => [
        String(level),
        { lower: Array(length).fill(null), upper: Array(length).fill(null) },
      ]),
    ),
  };
}

async function evaluateTest() {
  // /api/start reads/resamples the selected file and initializes the settings
  // in a server session. It intentionally runs no model
  // prediction; fetchNextStep below initializes only the first observed state.
  await closeSimulation();
  setBusy(true, "Opening the selected test file. No test predictions are precomputed.");
  ui.play.disabled = true;
  ui.slider.disabled = true;
  try {
    const session = await request("/api/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        file: ui.file.value,
        percentile: Number(ui.alpha.value),
        persistence_windows: Number(ui.rho.value),
        injection: selectedInjection(),
      }),
    });
    result = makeResult(session);
    frame = -1;
    ui.slider.min = "0";
    ui.slider.max = "0";
    ui.slider.value = "0";
    ui.status.textContent = [
      session.file,
      `First window initializes state at ${session.initialization_end_seconds.toFixed(1)} s`,
      `First transition is scored at ${session.first_score_seconds.toFixed(1)} s`,
      `${session.streaming_stride_seconds.toFixed(1)} s rolling updates | ${session.num_samples} draws`,
      `α=${formatAlpha(session.alpha_percentile)} | ρ=${session.persistence_required_windows} windows`,
    ].join("\n");

    // The first request performs only the encoder pass needed to initialize
    // observed state. It does not run or cache any later test inference.
    await fetchNextStep();
    ui.play.disabled = result.done;
    startPlayback();
  } catch (error) {
    ui.status.textContent = error.message;
    result = null;
    draw();
  } finally {
    setBusy(false);
  }
}

function startPlayback() {
  // Playback begins only after window zero has initialized server state.
  if (!result || result.live_end_sample < 0 || result.done) return;
  stopPlayback();
  playing = true;
  ui.play.textContent = "\u2016";
  ui.play.setAttribute("aria-label", "Pause");
  schedulePlaybackTick(playbackDelayMs());
}

function stopPlayback() {
  if (timer !== null) window.clearTimeout(timer);
  timer = null;
  playing = false;
  ui.play.textContent = "\u25B6";
  ui.play.setAttribute("aria-label", "Play");
}

function playbackDelayMs() {
  // At 1x, one request is separated by the physical streaming stride. Higher
  // factors accelerate the simulation without changing which windows are used.
  if (!result) return 100;
  const speed = Math.max(1, Number(ui.playback.value));
  return result.streaming_stride_seconds * 1000 / speed;
}

function schedulePlaybackTick(delayMs) {
  if (!playing || settingsInFlight) return;
  if (timer !== null) window.clearTimeout(timer);
  timer = window.setTimeout(playbackTick, Math.max(0, delayMs));
}

async function playbackTick() {
  timer = null;
  if (!playing || !result || settingsInFlight) return;

  // Moving the slider backward is inspection only. Playback walks through
  // already available samples first and resumes inference at the live edge.
  if (frame < result.live_end_sample) {
    frame = Math.min(
      result.live_end_sample,
      frame + result.streaming_stride_samples,
    );
    ui.slider.value = String(frame);
    draw();
    schedulePlaybackTick(playbackDelayMs());
    return;
  }
  if (result.done) {
    stopPlayback();
    ui.status.textContent += "\nSimulation complete.";
    return;
  }

  const startedAt = performance.now();
  try {
    // This request is the only place a future rolling window is evaluated.
    // Pausing playback therefore pauses model inference itself.
    await fetchNextStep();
  } catch (error) {
    stopPlayback();
    ui.status.textContent = error.message;
    return;
  }
  const inferenceMs = performance.now() - startedAt;
  schedulePlaybackTick(playbackDelayMs() - inferenceMs);
}

function applyStep(point) {
  /*
   * Merge one server window into browser histories.
   *
   * point arrays are window-local [T,target]. sample_indices maps local offset
   * j to a file-global sample. All T rows update observed and retrospective
   * reconstruction arrays. Only offsets new_tail_start_offset..T-1 update
   * online reconstruction, CRPS, and anomaly arrays.
   */
  const sampleIndices = point.sample_indices;
  const settings = {
    alpha_percentile: point.alpha_percentile,
    persistence_required_windows: point.persistence_required_windows,
    window_gate_thresholds: { ...point.window_gate_thresholds },
    injection: point.injection,
  };
  for (let offset = 0; offset < sampleIndices.length; offset += 1) {
    const sampleIndex = sampleIndices[offset];
    result.time_sec[sampleIndex] = point.time_sec[offset];
    result.observed[sampleIndex] = point.observed[offset];
    result.clean_observed[sampleIndex] = point.clean_observed[offset];
    if (point.initialized) result.settings_at_sample[sampleIndex] = settings;

    if (!point.initialized) {
      // A physical sample may occur in several overlapping windows. The newest
      // full-window prediction replaces the earlier diagnostic reconstruction.
      // This branch does not change onlineMedian or online anomaly history.
      result.median[sampleIndex] = point.median[offset];
      for (const [level, bounds] of Object.entries(point.intervals)) {
        result.intervals[level].lower[sampleIndex] = bounds.lower[offset];
        result.intervals[level].upper[sampleIndex] = bounds.upper[offset];
      }
    }
  }

  if (!point.initialized) {
    result.window_decisions.push({
      start: sampleIndices[0],
      tailStart: sampleIndices[point.new_tail_start_offset],
      end: sampleIndices[sampleIndices.length - 1],
      gate: point.window_gate_anomaly,
      persistent: point.window_persistent_anomaly,
      runLength: point.window_persistence_run_length,
      injected: point.window_injected,
      eligible: point.window_eligible_anomaly,
    });

    // Online reconstruction, CRPS, and persistence are written together for the
    // new tail. Once written, these physical indices never appear in a future
    // tail, so later overlapping windows cannot revise an online decision.
    const tailStart = point.new_tail_start_offset;
    for (let offset = tailStart; offset < sampleIndices.length; offset += 1) {
      const sampleIndex = sampleIndices[offset];
      const tailOffset = offset - tailStart;
      result.crps[sampleIndex] = point.crps[offset];
      result.settings_at_sample[sampleIndex] = settings;
      result.onlineMedian[sampleIndex] = point.median[offset];
      for (const [level, bounds] of Object.entries(point.intervals)) {
        result.onlineIntervals[level].lower[sampleIndex] = bounds.lower[offset];
        result.onlineIntervals[level].upper[sampleIndex] = bounds.upper[offset];
      }
      result.window_gate_score[sampleIndex] = result.targets.map(
        name => point.window_gate_scores[name],
      );
      result.gate_anomaly[sampleIndex] = point.new_tail_gate_anomaly[tailOffset];
      result.persistent_anomaly[sampleIndex] =
        point.new_tail_persistent_anomaly[tailOffset];
      result.persistence_run_length[sampleIndex] =
        point.new_tail_persistence_run_length[tailOffset];
      result.injected[sampleIndex] = point.window_injected;
      result.injection_attempted[sampleIndex] = point.window_injection_attempted;
      result.eligible_anomaly[sampleIndex] = point.window_eligible_anomaly;
      result.injection_run_length[sampleIndex] = point.window_injection_run_length;
      result.scored_samples += 1;
    }
  }

  result.processed_steps = point.step_index + 1;
  result.done = point.done;
  result.live_end_sample = sampleIndices[sampleIndices.length - 1];
  frame = result.live_end_sample;
}

function fetchNextStep() {
  if (stepInFlight) return stepPromise;
  if (!result || result.done || settingsInFlight) return Promise.resolve();
  stepPromise = runNextStep();
  return stepPromise;
}

async function runNextStep() {
  // Guard against double clicks/timer overlap. The server also serializes model
  // calls, but preventing duplicate requests here avoids unnecessary waiting.
  stepInFlight = true;
  syncThresholdControls();
  try {
    const point = await request("/api/step", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: result.session_id }),
    });
    if (!Object.hasOwn(point, "observed")) {
      result.done = true;
      return;
    }

    applyStep(point);
    ui.slider.max = String(result.live_end_sample);
    ui.slider.value = String(frame);
    ui.slider.disabled = result.live_end_sample < 1;
    const currentTime = result.time_sec[result.live_end_sample];
    ui.status.textContent = [
      result.file,
      `Model windows: ${result.processed_steps} / ${result.total_steps}`,
      `Current flight time: ${currentTime.toFixed(1)} s`,
      point.initialized
        ? "Observed latent state initialized; no anomaly score yet."
        : `${result.scored_samples} physical samples scored once`,
      `${result.streaming_stride_seconds.toFixed(2)} s per live model update`,
    ].join("\n");
    draw();
  } finally {
    stepInFlight = false;
    syncThresholdControls();
  }
}

async function closeSimulation() {
  // Release the server's loaded file, generator, latent state, and persistence
  // counters before opening a different test or recalibrating.
  stopPlayback();
  ui.play.disabled = true;
  if (!result?.session_id) {
    result = null;
    frame = -1;
    return;
  }
  const sessionId = result.session_id;
  result = null;
  frame = -1;
  try {
    await request("/api/stop", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId }),
    });
  } catch (_) {
    // A stale session is already unusable; a new session can still start.
  }
}

function resizeCanvases() {
  // Canvas drawing coordinates use CSS pixels. The backing bitmap is multiplied
  // by devicePixelRatio for sharp lines, then the context transform restores CSS
  // pixel coordinates for all plotting helpers.
  for (const canvas of [ui.signalCanvas, ui.crpsCanvas]) {
    const rect = canvas.getBoundingClientRect();
    const scale = window.devicePixelRatio || 1;
    canvas.width = Math.max(1, Math.floor(rect.width * scale));
    canvas.height = Math.max(1, Math.floor(rect.height * scale));
    canvas.getContext("2d").setTransform(scale, 0, 0, scale, 0, 0);
  }
  draw();
}

function draw() {
  drawSignal();
  drawCrps();
  updateMetrics();
}

function visibleRange() {
  // Bound drawing work and preserve readable horizontal resolution on long
  // flights. The underlying browser arrays still retain all evaluated samples.
  const maxPoints = 600;
  return [Math.max(0, frame - maxPoints + 1), frame];
}

function finiteTarget(row, target) {
  // Null rows represent samples that have not arrived or have not been scored.
  // Convert booleans to 0/1 as well so one helper can inspect anomaly arrays.
  if (!Array.isArray(row)) return null;
  const value = Number(row[target]);
  return Number.isFinite(value) ? value : null;
}

function drawSignal() {
  const canvas = ui.signalCanvas;
  const ctx = canvas.getContext("2d");
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  ctx.clearRect(0, 0, width, height);
  // The dropdown changes only which stored reconstruction is shown. It does not
  // rerun inference and never changes CRPS or anomaly decisions.
  const onlineView = ui.signalView.value === "online";
  drawEmptyBackground(
    ctx,
    width,
    height,
    selectedNodeTitle() + (onlineView
      ? "Observed and online new-tail reconstruction"
      : "Observed and latest full-window reconstruction"),
  );
  if (!result || frame < 0) return;

  const target = Number(ui.target.value);
  const medianRows = onlineView ? result.onlineMedian : result.median;
  const intervalRows = onlineView ? result.onlineIntervals : result.intervals;
  const [start, end] = visibleRange();
  const values = [];
  const lower = [], upper = [], observed = [], median = [], clean = [];
  for (let i = start; i <= end; i += 1) {
    const observedValue = finiteTarget(result.observed[i], target);
    const cleanValue = finiteTarget(result.clean_observed[i], target);
    const medianValue = finiteTarget(medianRows[i], target);
    const lowerValue = finiteTarget(intervalRows["90"].lower[i], target);
    const upperValue = finiteTarget(intervalRows["90"].upper[i], target);
    if (observedValue !== null) {
      values.push(observedValue);
      observed.push([i, observedValue]);
    }
    if (cleanValue !== null) {
      values.push(cleanValue);
      clean.push([i, cleanValue]);
    }
    if (medianValue !== null) {
      values.push(medianValue);
      median.push([i, medianValue]);
    }
    if (lowerValue !== null && upperValue !== null) {
      values.push(lowerValue, upperValue);
      lower.push([i, lowerValue]);
      upper.push([i, upperValue]);
    }
  }
  const axes = makeAxes(width, height, start, end, values);
  drawFlaggedWindows(ctx, axes, target, start, end);
  drawGrid(ctx, axes);
  drawBand(ctx, lower, upper, axes, "rgba(40, 103, 168, .18)");
  drawLine(ctx, clean, axes, "#9aa69f", 1, true);
  drawLine(ctx, observed, axes, "#17201b", 1.5);
  drawLine(ctx, median, axes, "#2867a8", 2.3);
  drawSettingMarkers(ctx, axes, start, end);
}

function drawCrps() {
  const canvas = ui.crpsCanvas;
  const ctx = canvas.getContext("2d");
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  ctx.clearRect(0, 0, width, height);
  drawEmptyBackground(
    ctx,
    width,
    height,
    selectedNodeTitle() + "Window gate score · median normalized CRPS",
  );
  if (!result || frame < 0) return;

  const target = Number(ui.target.value);
  const targetName = result.targets[target];
  const [start, end] = visibleRange();
  const initialSettings = settingsAtPosition(start - 0.5);
  const thresholds = [[start - 0.5, initialSettings.window_gate_thresholds[targetName]]];
  for (const change of result.settings_changes) {
    if (change.sample <= start - 0.5 || change.sample > end + 0.5) continue;
    thresholds.push([change.sample, thresholds.at(-1)[1]]);
    thresholds.push([change.sample, change.window_gate_thresholds[targetName]]);
  }
  thresholds.push([end + 0.5, thresholds.at(-1)[1]]);
  const settings = settingsAtPosition(end + 0.5);
  const threshold = settings.window_gate_thresholds[targetName];
  const values = thresholds.map(point => point[1]);
  const scores = [];
  for (let i = start; i <= end; i += 1) {
    const score = finiteTarget(result.window_gate_score[i], target);
    if (score !== null) {
      values.push(score);
      // Each window has one score. Keep it flat across its newly arrived
      // samples, with a vertical step at the next window boundary.
      scores.push([i - 0.5, score]);
      scores.push([i + 0.5, score]);
    }
  }
  const axes = makeAxes(width, height, start, end, values, 0);
  drawFlaggedWindows(ctx, axes, target, start, end);
  drawGrid(ctx, axes);
  drawLine(ctx, scores, axes, "#7446a8", 2.1);
  drawLine(ctx, thresholds, axes, "#be3f34", 1.5, true);
  ctx.save();
  ctx.fillStyle = "#be3f34";
  ctx.font = "11px Aptos, Segoe UI, sans-serif";
  ctx.textAlign = "right";
  ctx.fillText(
    `Threshold ${threshold.toFixed(4)} (α=${formatAlpha(settings.alpha_percentile)})`,
    axes.left + axes.plotWidth,
    Math.max(axes.top + 12, axes.y(threshold) - 6),
  );
  ctx.restore();
  drawSettingMarkers(ctx, axes, start, end);
}

function settingsAtPosition(sample) {
  let settings = result.settings_changes[0];
  for (const change of result.settings_changes) {
    if (change.sample > sample) break;
    settings = change;
  }
  return settings;
}

function drawSettingMarkers(ctx, axes, start, end) {
  // Group changes at the same time (including the initial settings) so both
  // colors remain visible. The labels sit in separate rows above the traces.
  const groups = new Map();
  for (const change of result.settings_changes) {
    if (change.sample < start - 0.5 || change.sample > end + 0.5) continue;
    if (!groups.has(change.sample)) groups.set(change.sample, { alpha: [], rho: [] });
    const group = groups.get(change.sample);
    if (change.changed.includes("alpha")) group.alpha.push(formatAlpha(change.alpha_percentile));
    if (change.changed.includes("rho")) group.rho.push(String(change.persistence_required_windows));
  }

  ctx.save();
  ctx.font = "11px Aptos, Segoe UI, sans-serif";
  ctx.lineWidth = 1.5;
  for (const [sample, group] of groups) {
    const both = group.alpha.length && group.rho.length;
    for (const [key, symbol, color, row] of [
      ["alpha", "α", "#087f5b", 0], ["rho", "ρ", "#2867a8", 1],
    ]) {
      if (!group[key].length) continue;
      const edge = axes.left + axes.plotWidth;
      // At a shared boundary, use adjacent green and blue lines.
      const center = both
        ? Math.max(axes.left + 3, Math.min(edge - 3, axes.x(sample)))
        : axes.x(sample);
      const x = center + (both ? (row === 0 ? -2 : 2) : 0);
      ctx.strokeStyle = color;
      ctx.setLineDash(row === 0 ? [] : [4, 3]);
      ctx.beginPath();
      ctx.moveTo(x, axes.top);
      ctx.lineTo(x, axes.top + axes.plotHeight);
      ctx.stroke();
      const label = `${symbol}=${group[key].join("→")}`;
      const labelWidth = ctx.measureText(label).width;
      const labelX = Math.max(axes.left + 2, Math.min(x + 4, edge - labelWidth - 2));
      ctx.fillStyle = color;
      ctx.fillText(label, labelX, axes.top - 23 + row * 14);
    }
  }
  ctx.restore();
}

function drawEmptyBackground(ctx, width, height, title) {
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, width, height);
  ctx.fillStyle = "#17201b";
  ctx.font = "700 12px Aptos, Segoe UI, sans-serif";
  ctx.fillText(title, 52, 19);
}

function selectedNodeTitle() {
  if (!result) return "";
  const target = Number(ui.target.value);
  return `${result.target_nodes[target]} · ${result.targets[target]} — `;
}

function makeAxes(width, height, start, end, values, forcedMin = null) {
  // Derive stable affine maps from sample index/value to canvas coordinates.
  // Empty plots fall back to [0,1] instead of producing infinities.
  const finite = values.filter(Number.isFinite);
  let min = finite.length ? Math.min(...finite) : 0;
  let max = finite.length ? Math.max(...finite) : 1;
  if (forcedMin !== null) min = Math.min(min, forcedMin);
  const padding = Math.max((max - min) * 0.08, 1e-4);
  min -= forcedMin === 0 ? 0 : padding;
  max += padding;
  const left = 52, right = 14, top = 58, bottom = 22;
  const plotWidth = Math.max(1, width - left - right);
  const plotHeight = Math.max(1, height - top - bottom);
  return {
    left, right, top, bottom, plotWidth, plotHeight, min, max,
    x: index => left + ((index - start + 0.5) / Math.max(1, end - start + 1)) * plotWidth,
    y: value => top + plotHeight - ((value - min) / Math.max(1e-9, max - min)) * plotHeight,
  };
}

function drawGrid(ctx, axes) {
  ctx.strokeStyle = "#e2e6e2";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i += 1) {
    const y = axes.top + (axes.plotHeight * i / 4);
    ctx.beginPath();
    ctx.moveTo(axes.left, y);
    ctx.lineTo(axes.left + axes.plotWidth, y);
    ctx.stroke();
    const value = axes.max - ((axes.max - axes.min) * i / 4);
    ctx.fillStyle = "#607067";
    ctx.font = "10px Aptos, Segoe UI, sans-serif";
    ctx.fillText(value.toFixed(2), 4, y + 3);
  }
}

function drawLine(ctx, points, axes, color, width, dashed = false) {
  if (!points.length) return;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  if (dashed) ctx.setLineDash([6, 5]);
  ctx.beginPath();
  points.forEach(([x, y], index) => {
    if (index === 0) ctx.moveTo(axes.x(x), axes.y(y));
    else ctx.lineTo(axes.x(x), axes.y(y));
  });
  ctx.stroke();
  ctx.restore();
}

function drawBand(ctx, lower, upper, axes, color) {
  if (!lower.length || lower.length !== upper.length) return;
  ctx.fillStyle = color;
  ctx.beginPath();
  lower.forEach(([x, y], index) => {
    if (index === 0) ctx.moveTo(axes.x(x), axes.y(y));
    else ctx.lineTo(axes.x(x), axes.y(y));
  });
  for (let i = upper.length - 1; i >= 0; i -= 1) {
    ctx.lineTo(axes.x(upper[i][0]), axes.y(upper[i][1]));
  }
  ctx.closePath();
  ctx.fill();
}

function drawFlaggedWindows(ctx, axes, target, visibleStart, visibleEnd) {
  for (const decision of result.window_decisions) {
    if (decision.end < visibleStart || decision.tailStart > visibleEnd) continue;
    // Scores concern the new tail. With overlap, shading the full context
    // would paint a later outcome over an earlier window's ground truth.
    const first = Math.max(decision.tailStart, visibleStart);
    const last = Math.min(decision.end, visibleEnd);
    const left = axes.x(first - 0.5);
    const width = axes.x(last + 0.5) - left;
    const outcome = detectionOutcome(decision.persistent[target], decision.eligible[target]);
    if (outcome.fill) {
      ctx.fillStyle = outcome.fill;
      ctx.fillRect(left, axes.top, width, axes.plotHeight);
    }
    if (decision.injected[target]) {
      ctx.fillStyle = "#e67e22";
      ctx.fillRect(left, axes.top + axes.plotHeight - 4, width, 4);
    }
  }
}

function detectionOutcome(flagged, eligible) {
  if (eligible && flagged) return { label: "CAUGHT (TP)", color: "#087f5b", fill: "rgba(8, 127, 91, .16)" };
  if (eligible) return { label: "MISSED (FN)", color: "#be3f34", fill: "rgba(190, 63, 52, .16)" };
  if (flagged) return { label: "FALSE ALERT (FP)", color: "#9b7600", fill: "rgba(224, 171, 0, .20)" };
  return { label: "NORMAL (TN)", color: "#607067", fill: null };
}

function formatTargetValue(rows, index, target, decimals) {
  const value = finiteTarget(rows[index], target);
  return value === null ? "-" : value.toFixed(decimals);
}

function updateMetrics() {
  // The metric panel follows the selected slider sample. Reconstruction median
  // follows the signal-view dropdown; CRPS/persistence always remain online.
  if (!result || frame < 0) {
    ui.activeSettings.textContent = "";
    ui.observed.textContent = "-";
    ui.median.textContent = "-";
    ui.crps.textContent = "-";
    ui.threshold.textContent = "-";
    ui.persistence.textContent = "-";
    ui.anomaly.textContent = "-";
    ui.injected.textContent = "-";
    ui.frame.textContent = "No test loaded";
    return;
  }
  ui.activeSettings.textContent = `Live settings: α=${formatAlpha(result.alpha_percentile)}, ρ=${result.persistence_required_windows}`;
  const target = Number(ui.target.value);
  const targetName = result.targets[target];
  const settings = result.settings_at_sample[frame];
  const medianRows = ui.signalView.value === "online"
    ? result.onlineMedian
    : result.median;
  const gate = finiteTarget(result.gate_anomaly[frame], target);
  const persistent = finiteTarget(result.persistent_anomaly[frame], target);
  const runLength = finiteTarget(result.persistence_run_length[frame], target);
  const injectionCount = finiteTarget(result.injection_run_length[frame], target);
  const eligible = finiteTarget(result.eligible_anomaly[frame], target);
  let state = "UNSCORED";
  let stateColor = "#607067";
  if (persistent !== null) {
    const outcome = detectionOutcome(persistent === 1, eligible === 1);
    state = outcome.label;
    stateColor = outcome.color;
    if (persistent === 0 && eligible === 0 && injectionCount > 0) {
      state = "INJECTED < ρ";
    } else if (persistent === 0 && eligible === 0 && gate === 1) {
      state = "FLAGGED < ρ";
    }
  }

  ui.observed.textContent = formatTargetValue(result.observed, frame, target, 2);
  ui.median.textContent = formatTargetValue(medianRows, frame, target, 2);
  ui.crps.textContent = formatTargetValue(result.crps, frame, target, 4);
  const gateScore = finiteTarget(result.window_gate_score[frame], target);
  const gateThreshold = settings.window_gate_thresholds[targetName];
  ui.threshold.textContent = gateScore === null
    ? `- / ${gateThreshold.toFixed(4)}`
    : `${gateScore.toFixed(4)} / ${gateThreshold.toFixed(4)}`;
  ui.persistence.textContent = runLength === null
    ? `- / ${settings.persistence_required_windows}`
    : `${runLength} / ${settings.persistence_required_windows}`;
  ui.injected.textContent = injectionCount === null
    ? "-" : `${injectionCount} / ${settings.persistence_required_windows}`;
  if (finiteTarget(result.injection_attempted[frame], target) === 1
      && finiteTarget(result.injected[frame], target) === 0) {
    ui.injected.textContent += " (no effect)";
  }
  ui.anomaly.textContent = state;
  ui.anomaly.style.color = stateColor;
  const seconds = result.time_sec[frame];
  ui.frame.textContent = `sample ${frame} | ${seconds.toFixed(1)} s | live ${result.live_end_sample}`;
}

function shortPath(path) {
  const parts = path.split("/");
  return parts.slice(-2).join("/");
}

function formatAlpha(percentile) {
  return String(Number(percentile) / 100);
}

async function protocolChanged() {
  updateCalibrationState();
  syncThresholdControls();
  if (!result) {
    ui.status.textContent = statusDescription();
    return;
  }
  if (settingsInFlight) return;
  settingsInFlight = true;
  syncThresholdControls();
  if (timer !== null) window.clearTimeout(timer);
  timer = null;
  const session = result;
  const percentile = Number(ui.alpha.value);
  const persistence = Number(ui.rho.value);
  const injection = selectedInjection();
  ui.status.textContent = "Applying settings…";
  try {
    // Finish a window already being evaluated, then update before the next one.
    // This also keeps browser history in the same order as the server state.
    if (stepInFlight) await stepPromise;
    const settings = await request("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: session.session_id,
        percentile,
        persistence_windows: persistence,
        injection,
      }),
    });
    if (result !== session) return;
    applySettings(settings);
    frame = result.live_end_sample;
    ui.slider.value = String(frame);
    ui.status.textContent = [
      `Applied α=${formatAlpha(settings.alpha_percentile)}, ρ=${settings.persistence_required_windows}.`,
      settings.alpha_changed
        ? "The new threshold applies to the next window. Detection counters reset."
        : settings.rho_changed
          ? "Persistence updated using current detection and injection counts."
          : "Detection settings unchanged.",
      settings.injection_changed ? "Injection settings apply next window; any active episode ends." : "",
    ].join("\n");
    draw();
  } catch (error) {
    if (result === session) {
      ui.alpha.value = String(result.alpha_percentile);
      ui.rho.value = String(result.persistence_required_windows);
      showInjection(result.injection);
      updateCalibrationState();
    }
    ui.status.textContent = error.message;
  } finally {
    settingsInFlight = false;
    syncThresholdControls();
    if (playing) schedulePlaybackTick(playbackDelayMs());
  }
}

function applySettings(settings) {
  result.alpha_percentile = settings.alpha_percentile;
  result.window_gate_thresholds = { ...settings.window_gate_thresholds };
  result.persistence_required_windows = settings.persistence_required_windows;
  result.injection = settings.injection;
  const changed = [];
  if (settings.alpha_changed) changed.push("alpha");
  if (settings.rho_changed) changed.push("rho");
  if (changed.length) {
    result.settings_changes.push({
      sample: settings.change_sample,
      changed,
      alpha_percentile: settings.alpha_percentile,
      persistence_required_windows: settings.persistence_required_windows,
      window_gate_thresholds: { ...settings.window_gate_thresholds },
    });
  }

  // Only the current alert is reevaluated for rho. Earlier windows retain their
  // original flags; alpha changes never rescore a completed window.
  const flags = settings.current_window_persistent_anomaly;
  const current = result.window_decisions.at(-1);
  if (flags && current) {
    current.persistent = flags;
    current.eligible = settings.current_window_eligible_anomaly;
    const windowSettings = {
      ...result.settings_at_sample[current.end],
      persistence_required_windows: settings.persistence_required_windows,
    };
    for (let i = current.tailStart; i <= current.end; i += 1) {
      result.persistent_anomaly[i] = flags;
      result.eligible_anomaly[i] = current.eligible;
      result.settings_at_sample[i] = windowSettings;
    }
  }
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

ui.calibrate.addEventListener("click", calibrate);
ui.evaluate.addEventListener("click", evaluateTest);
ui.play.addEventListener("click", () => playing ? stopPlayback() : startPlayback());
ui.playback.addEventListener("change", () => { if (playing) startPlayback(); });
ui.alpha.addEventListener("change", protocolChanged);
ui.rho.addEventListener("change", protocolChanged);
for (const control of injectionControls()) control.addEventListener("change", protocolChanged);
ui.slider.addEventListener("input", () => {
  stopPlayback();
  frame = Number(ui.slider.value);
  draw();
});
ui.target.addEventListener("change", draw);
ui.signalView.addEventListener("change", draw);
window.addEventListener("resize", resizeCanvases);
window.addEventListener("beforeunload", () => {
  // sendBeacon is allowed to finish while the page is closing, unlike fetch.
  // Releasing the session avoids retaining a large resampled flight on server.
  if (!result?.session_id) return;
  const body = new Blob(
    [JSON.stringify({ session_id: result.session_id })],
    { type: "application/json" },
  );
  navigator.sendBeacon("/api/stop", body);
});

loadStatus().catch(error => {
  ui.status.textContent = error.message;
  setBusy(true);
});
