// Run with: node --test tests/test_frontend_display.js
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const test = require("node:test");
const path = require("node:path");

const root = path.resolve(__dirname, "..");
const script = fs.readFileSync(path.join(root, "frontend/static/app.js"), "utf8");
const html = fs.readFileSync(path.join(root, "frontend/static/index.html"), "utf8");
const targets = ["rpm", "duration", "fuel", "egt"];
const thresholds95 = { rpm: 5, duration: 6, fuel: 7, egt: 8 };
const thresholds99 = { rpm: 10, duration: 11, fuel: 12, egt: 13 };
const session = {
  session_id: "test", file: "flight.txt", targets, target_nodes: ["N", "D", "F", "Y"],
  total_file_samples: 24, total_steps: 12, interval_levels: [90],
  streaming_stride_samples: 2, streaming_stride_seconds: 4,
  alpha_percentile: 95, persistence_required_windows: 5,
  window_gate_thresholds: thresholds95,
  injection: { node: "N", anomaly_type: "off", probability: 0.2, mode: "windows", duration: 5 },
};

function point(index, overrides = {}) {
  const initialized = index === 0;
  return {
    ...session, step_index: index, initialized, done: false,
    sample_indices: [index * 2, index * 2 + 1], time_sec: [index * 4, index * 4 + 2],
    observed: [[1, 2, 3, 4], [2, 3, 4, 5]], median: [[1, 2, 3, 4], [2, 3, 4, 5]],
    clean_observed: [[1, 2, 3, 4], [2, 3, 4, 5]],
    crps: [[100, 200, 300, 400], [100, 200, 300, 400]],
    intervals: { 90: { lower: [[0, 1, 2, 3], [1, 2, 3, 4]], upper: [[2, 3, 4, 5], [3, 4, 5, 6]] } },
    window_gate_scores: { rpm: 8, duration: 2, fuel: 3, egt: 4 },
    new_tail_start_offset: initialized ? null : 0,
    window_gate_anomaly: [true, false, false, false],
    window_persistent_anomaly: [false, false, false, false],
    window_persistence_run_length: [index, 0, 0, 0],
    window_injected: [false, false, false, false],
    window_injection_attempted: [false, false, false, false],
    window_eligible_anomaly: [false, false, false, false],
    window_injection_run_length: [0, 0, 0, 0],
    new_tail_gate_anomaly: Array(2).fill([true, false, false, false]),
    new_tail_persistent_anomaly: Array(2).fill([false, false, false, false]),
    new_tail_persistence_run_length: Array(2).fill([index, 0, 0, 0]),
    ...overrides,
  };
}

function settings(overrides = {}) {
  return {
    ...session, alpha_changed: false, rho_changed: false,
    change_sample: 7.5, current_window_persistent_anomaly: null,
    current_window_eligible_anomaly: [false, false, false, false],
    ...overrides,
  };
}

function canvasContext() {
  const stack = [];
  let points = [];
  return {
    strokes: [], texts: [], fills: [], dash: [],
    save() {
      stack.push({ strokeStyle: this.strokeStyle, fillStyle: this.fillStyle,
        lineWidth: this.lineWidth, dash: [...this.dash], font: this.font, textAlign: this.textAlign });
    },
    restore() { Object.assign(this, stack.pop()); },
    clearRect() { this.strokes = []; this.texts = []; this.fills = []; },
    fillRect(...args) { this.fills.push({ color: this.fillStyle, args }); },
    fillText(text, x, y) { this.texts.push({ text, x, y }); },
    measureText(text) { return { width: text.length * 6 }; },
    beginPath() { points = []; },
    moveTo(x, y) { points.push([x, y]); },
    lineTo(x, y) { points.push([x, y]); },
    setLineDash(dash) { this.dash = [...dash]; },
    stroke() { this.strokes.push({ color: this.strokeStyle, dash: [...this.dash], points: [...points] }); },
    closePath() {}, fill() {}, setTransform() {},
  };
}

function display() {
  const elements = new Map([...html.matchAll(/id="([^"]+)"/g)].map((match) => {
    const ctx = canvasContext();
    return [match[1], {
      value: "0", clientWidth: 900, clientHeight: 300, disabled: false,
      textContent: "", style: {}, classList: { toggle() {} },
      addEventListener() {}, setAttribute() {},
      getContext() { return ctx; },
    }];
  }));
  const timers = new Map();
  let timerId = 0;
  const context = vm.createContext({
    document: { getElementById: id => elements.get(id) },
    window: {
      addEventListener() {},
      setTimeout(fn) { timers.set(++timerId, fn); return timerId; },
      clearTimeout(id) { timers.delete(id); },
    },
    fetch: () => new Promise(() => {}),
  });
  vm.runInContext(script, context);
  const run = code => vm.runInContext(code, context);
  const read = code => JSON.parse(run(`JSON.stringify(${code})`));
  run(`result = makeResult(${JSON.stringify(session)}); ui.signalView.value = 'online';
    ui.alpha.value = '95'; ui.rho.value = '5';
    showInjection(result.injection);
    serverStatus = { available_alpha_percentiles: [95, 99] };`);
  for (let index = 0; index <= 3; index++) run(`applyStep(${JSON.stringify(point(index))});`);
  return { context, run, read, elements, timers };
}

function respond(payload, ok = true) {
  return Promise.resolve({ ok, json: async () => payload });
}

function verticalMarkers(ctx) {
  return ctx.strokes.filter(s => s.points.length === 2 && s.points[0][0] === s.points[1][0]
    && ["#087f5b", "#2867a8"].includes(s.color));
}

test("rho immediately updates only the current alert and marks both plots", async () => {
  const d = display();
  d.context.fetch = () => respond(settings({
    rho_changed: true, persistence_required_windows: 2,
    current_window_persistent_anomaly: [true, false, false, false],
  }));
  await d.run("ui.rho.value = '2'; protocolChanged();");
  assert.equal(d.read("playing"), false, "a paused replay must stay paused");
  assert.deepEqual(d.read("result.persistent_anomaly[7]"), [true, false, false, false]);
  assert.deepEqual(d.read("result.persistent_anomaly[5]"), [false, false, false, false]);
  assert.equal(d.read("result.settings_at_sample[5].persistence_required_windows"), 5);
  assert.equal(d.read("result.settings_at_sample[7].persistence_required_windows"), 2);
  for (const id of ["signalPlot", "crpsPlot"]) {
    const ctx = d.elements.get(id).getContext();
    assert.equal(verticalMarkers(ctx).length, 3, "two initial markers and one rho change");
    assert(ctx.texts.some(t => t.text === "α=0.95"));
    assert(ctx.texts.some(t => t.text === "ρ=5"));
    assert(ctx.texts.some(t => t.text === "ρ=2"));
    assert.equal(ctx.fills.filter(f => f.color === "rgba(224, 171, 0, .20)").length, 1);
  }
  d.run("ui.target.value = '1'; draw();");
  assert.equal(d.elements.get("signalPlot").getContext().fills
    .filter(f => f.color === "rgba(224, 171, 0, .20)").length, 0);
});

test("alpha threshold history and markers survive scrubbing and node changes", async () => {
  const d = display();
  const history = d.read("result.window_gate_score");
  d.context.fetch = () => respond(settings({
    alpha_changed: true, alpha_percentile: 99, window_gate_thresholds: thresholds99,
  }));
  await d.run("ui.alpha.value = '99'; protocolChanged();");
  assert.deepEqual(d.read("result.window_gate_score"), history);
  assert.equal(d.read("result.settings_at_sample[7].alpha_percentile"), 95);
  d.run(`applyStep(${JSON.stringify(point(4, { alpha_percentile: 99, window_gate_thresholds: thresholds99 }))}); draw();`);
  for (let target = 0; target < 4; target++) {
    d.run(`ui.target.value = '${target}'; draw();`);
    const ctx = d.elements.get("crpsPlot").getContext();
    const threshold = ctx.strokes.find(s => s.color === "#be3f34");
    assert.deepEqual(threshold.dash, [6, 5]);
    assert.equal(new Set(threshold.points.map(p => p[1])).size, 2, "old and new cutoffs must both remain");
    assert(ctx.texts.some(t => t.text === "α=0.99"));
    assert.equal(verticalMarkers(ctx).length, 3);
  }
  d.run("frame = 5; ui.target.value = '0'; draw();");
  assert.equal(verticalMarkers(d.elements.get("crpsPlot").getContext()).length, 2);
  assert.equal(d.elements.get("thresholdValue").textContent, "8.0000 / 5.0000");
  assert.equal(d.elements.get("persistenceValue").textContent, "2 / 5");
  assert(d.elements.get("activeSettings").textContent.includes("α=0.99"));
});

test("changing settings during inference waits for that window and resumes playback", async () => {
  const d = display();
  const requests = [];
  let finishStep;
  d.context.fetch = url => {
    requests.push(url);
    if (url === "/api/step") return new Promise(resolve => { finishStep = resolve; });
    assert.equal(url, "/api/settings");
    return respond(settings({ alpha_changed: true, alpha_percentile: 99,
      window_gate_thresholds: thresholds99, change_sample: 9.5 }));
  };
  const step = d.run("playing = true; fetchNextStep();");
  const change = d.run("ui.alpha.value = '99'; protocolChanged();");
  assert.deepEqual(requests, ["/api/step"]);
  assert.equal(d.elements.get("alphaSelect").disabled, true);
  finishStep({ ok: true, json: async () => point(4) });
  await Promise.all([step, change]);
  assert.deepEqual(requests, ["/api/step", "/api/settings"]);
  assert.equal(d.read("result.settings_at_sample[9].alpha_percentile"), 95);
  assert.equal(d.read("result.settings_changes.at(-1).sample"), 9.5);
  assert.equal(d.read("playing"), true);
  assert.equal(d.timers.size, 1);
  assert.equal(d.elements.get("alphaSelect").disabled, false);
});

test("rejected settings restore dropdowns without changing history", async () => {
  const d = display();
  d.context.fetch = () => respond({ error: "Calibration unavailable" }, false);
  await d.run("ui.alpha.value = '99'; protocolChanged();");
  assert.equal(d.elements.get("alphaSelect").value, "95");
  assert.equal(d.read("result.settings_changes.length"), 1);
  assert.equal(d.read("result.alpha_percentile"), 95);
  assert.equal(d.read("settingsInFlight"), false);
  assert.equal(d.elements.get("statusText").textContent, "Calibration unavailable");
});

test("both plots show per-node TP/FN/FP colors, injection strips, and the clean reference", () => {
  const d = display();
  d.run(`result = makeResult(${JSON.stringify(session)});
    applyStep(${JSON.stringify(point(0))});
    applyStep(${JSON.stringify(point(1, {
      observed: [[0, 0, 3, 4], [0, 0, 4, 5]],
      window_injected: [true, true, false, false],
      window_eligible_anomaly: [true, true, false, false],
      window_persistent_anomaly: [true, false, true, false],
      new_tail_persistent_anomaly: Array(2).fill([true, false, true, false]),
      window_injection_run_length: [5, 5, 0, 0],
    }))});`);
  const colors = ["rgba(8, 127, 91, .16)", "rgba(190, 63, 52, .16)", "rgba(224, 171, 0, .20)"];
  const labels = ["CAUGHT (TP)", "MISSED (FN)", "FALSE ALERT (FP)", "NORMAL (TN)"];
  for (let target = 0; target < 4; target++) {
    d.run(`ui.target.value = '${target}'; draw();`);
    for (const id of ["signalPlot", "crpsPlot"]) {
      const ctx = d.elements.get(id).getContext();
      const fills = ctx.fills.filter(f => colors.includes(f.color));
      assert.deepEqual(fills.map(f => f.color), target < 3 ? [colors[target]] : []);
      const strips = ctx.fills.filter(f => f.color === "#e67e22");
      assert.equal(strips.length, target < 2 ? 1 : 0);
      if (strips.length) assert.equal(strips[0].args[3], 4);
    }
    const original = d.elements.get("signalPlot").getContext().strokes.find(s => s.color === "#9aa69f");
    assert.deepEqual(original.dash, [6, 5]);
    assert.equal(d.elements.get("anomalyValue").textContent, labels[target]);
  }
  assert.notDeepEqual(d.read("result.observed[3]"), d.read("result.clean_observed[3]"));
});

test("rho rechecks current ground truth without marking short injections as missed", async () => {
  const d = display();
  d.run(`applyStep(${JSON.stringify(point(4, {
    window_injected: [true, false, false, false],
    window_injection_run_length: [1, 0, 0, 0],
  }))}); draw();`);
  assert.equal(d.elements.get("anomalyValue").textContent, "INJECTED < ρ");
  assert(!d.elements.get("crpsPlot").getContext().fills.some(f => f.color === "rgba(190, 63, 52, .16)"));
  const history = d.read("result.eligible_anomaly[7]");
  d.context.fetch = () => respond(settings({
    rho_changed: true, persistence_required_windows: 1, change_sample: 9.5,
    current_window_persistent_anomaly: [true, false, false, false],
    current_window_eligible_anomaly: [true, false, false, false],
  }));
  await d.run("ui.rho.value = '1'; protocolChanged();");
  assert.equal(d.elements.get("anomalyValue").textContent, "CAUGHT (TP)");
  assert.deepEqual(d.read("result.eligible_anomaly[9]"), [true, false, false, false]);
  assert.deepEqual(d.read("result.eligible_anomaly[7]"), history);
});

test("injection settings apply live without changing historical plots or alpha/rho markers", async () => {
  const d = display();
  const before = d.read("result.window_decisions");
  const injection = { ...session.injection, anomaly_type: "zero", node: "F", mode: "episodes", duration: 10 };
  d.context.fetch = (url, options) => {
    assert.equal(url, "/api/settings");
    assert.deepEqual(JSON.parse(options.body).injection, injection);
    return respond(settings({ injection_changed: true, injection }));
  };
  await d.run(`showInjection(${JSON.stringify(injection)}); protocolChanged();`);
  assert.deepEqual(d.read("result.injection"), injection);
  assert.deepEqual(d.read("result.window_decisions"), before);
  assert.equal(d.read("result.settings_changes.length"), 1);
  assert.equal(d.elements.get("injectionDuration").disabled, false);
  assert.equal(d.elements.get("injectionProbabilityLabel").textContent, "Start probability when idle");
});

test("an ineffective injection is identified without a strip or missed-anomaly color", () => {
  const d = display();
  d.run(`applyStep(${JSON.stringify(point(4, {
    window_injection_attempted: [true, false, false, false],
  }))}); draw();`);
  assert.equal(d.elements.get("injectionValue").textContent, "0 / 5 (no effect)");
  for (const id of ["signalPlot", "crpsPlot"]) {
    const ctx = d.elements.get(id).getContext();
    assert(!ctx.fills.some(f => ["#e67e22", "rgba(190, 63, 52, .16)"].includes(f.color)));
  }
});
