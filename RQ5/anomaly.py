"""RQ2 scoring and gated rollout with DAMADICS's recorded fault intervals."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from RQ2.common import channel_flags, make_count_row, stable_seed
from utils.anomaly_persistence import consecutive_persistence
from utils.masked_reconstruction_eval import (
    ALERT_CALIBRATION_STATISTIC, CALIBRATION_CONTEXT, CALIBRATION_MODE,
    CALIBRATION_STATISTIC, CRPS_NORMALIZATION, LIVE_GATE_RULE,
    PREDICTIVE_SCALE_FLOOR_FRACTION, new_tail_crps, new_tail_median_score,
)
from utils.numerical_checks import numerical_context
from utils.training import config_to_jsonable

from .data import DamadicsDataset, fault_events
from .evaluate import MODULE_NAMES, load_evaluator


FAULT_TYPES = ("f16", "f17", "f18")
TRUTH_NAMES = ("all", *FAULT_TYPES)
REPORTS = ("X", "F", "actuator")
COUNT_FIELDS = ("fault_windows", "clean_windows", "fault_alerts", "clean_alerts",
                "episodes", "detected_episodes", "skipped_windows")


def load_anomaly_evaluator(checkpoint_path, device=None):
    """Restore frozen settings/scaling; load nominal validation and fault days."""
    evaluator, checkpoint = load_evaluator(checkpoint_path, "val", device)
    config, normalization = evaluator.config, checkpoint["normalization"]
    assert normalization["actuator"] == 1, "This protocol evaluates actuator 1's seven bounded episodes"
    assert evaluator.target_node_names == evaluator.target_channel_names == ("X", "F")
    assert config.contemporaneous and config.masked_reconstruction_use_observed_target_history
    assert config.max_eval_batches == 0, "Use a checkpoint trained with full validation evaluation"
    evaluator.datasets["anomaly"] = DamadicsDataset(
        split="anomaly", data_dir=config.data_dir, split_dir=checkpoint_path.resolve().parent / "splits",
        actuator=normalization["actuator"], channels=tuple(normalization["channels"]),
        window_seconds=config.window_seconds, stride_seconds=config.stride_seconds,
        chunk_length=None, normalize=config.normalize,
        channel_mean=normalization["mean"], channel_std=normalization["std"],
    )
    assert len(evaluator.datasets["anomaly"].files) == 4, "Expected four reserved fault days"
    recorded_ids = {int(value) for run in evaluator.datasets["anomaly"].runs
                    for value in np.unique(run["event_id"]) if value > 0}
    expected_ids = {event["event_id"] for event in fault_events() if event["actuator"] == 1}
    assert recorded_ids == expected_ids, "The held-out files must contain all seven actuator-1 episodes"
    for name in MODULE_NAMES:
        getattr(evaluator, name).eval()
    return evaluator, checkpoint


@torch.no_grad()
def calibrate(evaluator, percentiles, num_samples, max_windows=0):
    """RQ2's teacher-forced calibration, with manifest-based validation files.

    This is the only data-specific replacement for the original calibrator,
    which discovers WR recordings through a hard-coded ``data_dir/val`` path.
    Prior sampling, scale-normalized CRPS, and tail aggregation are reused.
    """
    config = evaluator.config
    point_parts, window_parts = [], []
    windows_by_file = {}
    generator = evaluator.new_sampling_generator(seed_offset=0)
    for path in sorted(evaluator.datasets["val"].files):
        dataset = evaluator.datasets["val"].file_stream(path, max_windows)
        windows_by_file[path.name] = len(dataset)
        previous = None
        for batch_index, batch in enumerate(DataLoader(
            dataset, batch_size=config.streaming_evaluation_batch_size, shuffle=False
        )):
            window_offset = batch_index * config.streaming_evaluation_batch_size
            with numerical_context(path, window_offset):
                z = evaluator.encode_observed_sequence(batch["x"], regime=batch["regime"], initial_state=previous)
            first = int(previous is None)
            history = z if previous is None else torch.cat((previous, z), dim=0)
            previous = z[-1:].detach()
            if len(z) == first:
                continue  # A batch containing only the file-initialization window.
            with numerical_context(path, window_offset + first):
                result = evaluator.sample_encoded_transitions(
                    x_current=batch["x"][first:], current_z_observed=history[1:],
                    previous_z_observed=history[:-1], current_regime=batch["regime"][first:],
                    current_center_sec=batch["center_sec"][first:], num_samples=num_samples,
                    interval_levels=config.streaming_evaluation_interval_levels, generator=generator,
                )
            stride = evaluator.transition_stride_samples
            point_parts.append(new_tail_crps(result["crps"], stride).permute(0, 2, 1).reshape(-1, 2).numpy())
            window_parts.append(new_tail_median_score(result["normalized_crps"], stride).numpy())
        print(f"Calibrated {path.name}: {len(dataset) - 1} validation windows", flush=True)

    points, windows = np.concatenate(point_parts), np.concatenate(window_parts)
    assert np.isfinite(points).all() and np.isfinite(windows).all()
    checkpoint_path = evaluator.checkpoint_path
    common = dict(
        evaluation_mode=CALIBRATION_MODE, state_source="previous_observed_causal_state",
        target_context=CALIBRATION_CONTEXT, calibration_statistic=CALIBRATION_STATISTIC,
        alert_calibration_statistic=ALERT_CALIBRATION_STATISTIC, crps_normalization=CRPS_NORMALIZATION,
        predictive_scale_floor_fraction=PREDICTIVE_SCALE_FLOOR_FRACTION,
        live_gate_rule=LIVE_GATE_RULE, score_new_tail_only=True,
        checkpoint=str(checkpoint_path.resolve()), checkpoint_size=checkpoint_path.stat().st_size,
        checkpoint_mtime_ns=checkpoint_path.stat().st_mtime_ns, config=str(evaluator.config_path.resolve()),
        training_config=config_to_jsonable(config), contemporaneous=config.contemporaneous,
        targets=list(evaluator.target_channel_names), num_samples=num_samples, seed=config.seed,
        sample_rate_hz=config.sample_rate_hz, window_samples=evaluator.train_dataset.window_samples,
        streaming_stride_samples=evaluator.transition_stride_samples,
        streaming_stride_seconds=evaluator.transition_stride_seconds,
        interval_levels=[round(level * 100) for level in config.streaming_evaluation_interval_levels],
        validation_windows_by_file=windows_by_file,
        validation_scored_samples_by_file={name: (count - 1) * evaluator.transition_stride_samples
                                           for name, count in windows_by_file.items()},
        score_counts={name: len(points) for name in evaluator.target_channel_names},
        window_gate_score_counts={name: len(windows) for name in evaluator.target_channel_names},
        partial_evaluation=max_windows > 0,
    )
    return {f"{percentile:g}": {
        **common, "percentile": float(percentile),
        "thresholds": {name: float(np.percentile(points[:, i], percentile))
                       for i, name in enumerate(evaluator.target_channel_names)},
        "window_gate_thresholds": {name: float(np.percentile(windows[:, i], percentile))
                                   for i, name in enumerate(evaluator.target_channel_names)},
    } for percentile in percentiles}


def window_truth(dataset):
    """Any faulty sample marks the FULL window as a potential anomaly.

    count_file applies the requested persistence to these potential labels.
    Event membership lets episode rates include only eligible persistent runs.
    """
    indices = dataset.window_starts[:, None] + np.arange(dataset.window_samples)
    codes = dataset.runs[0]["fault_code"][indices]
    event_ids = dataset.runs[0]["event_id"][indices]
    assert (codes >= 0).all(), "Unknown fault intervals cannot be scored as clean"
    annotated = fault_events()
    events = [event for event in annotated if event["actuator"] == dataset.actuator
              and (event_ids == event["event_id"]).any()]
    return {
        "label": (codes > 0).any(axis=1),
        "by_type": {name: (codes == int(name[1:])).any(axis=1) for name in FAULT_TYPES},
        "events": events,
        "by_event": {event["event_id"]: (event_ids == event["event_id"]).any(axis=1) for event in events},
    }


def persistent_windows(flags, required, initialization_windows=1):
    """Start persistence after observation-informed initialization."""
    assert 1 <= initialization_windows < len(flags)
    persistent = np.zeros_like(flags, dtype=bool)
    persistent[initialization_windows:] = consecutive_persistence(
        flags[initialization_windows:], required_steps=required
    )[0]
    return persistent


@torch.no_grad()
def evaluate_file(evaluator, dataset, thresholds, seed, file_index, num_samples, traces,
                  initialization_windows=1):
    """Accept posterior states during initialization, then use the RQ2 gate."""
    assert 1 <= initialization_windows < len(dataset)
    generator = evaluator.new_sampling_generator(stable_seed(seed, "persistent_model", file_index))
    previous = evaluator.initialize_streaming_step(dataset)["selected_z"].detach()
    for step in range(1, initialization_windows):
        item = dataset[step]
        with numerical_context(dataset.file_path, step):
            previous = evaluator.encode_observed_sequence(
                item["x"].unsqueeze(0), regime=item["regime"].unsqueeze(0), initial_state=previous,
            )[-1:].detach()
        # Normal scoring draws [S,1,D] once per monitored node per window.
        # Consume the same draws here so later MC samples match a one-window
        # initialization run. No prior predictions or gates are used here.
        for _ in evaluator.target_node_names:
            torch.randn((num_samples, 1, evaluator.config.latent_dim), device=evaluator.device,
                        dtype=previous.dtype, generator=generator)
    flags = np.zeros((len(dataset), 2), dtype=bool)
    trace = None
    if traces:
        shape = (len(dataset.raw_x), 2)
        trace = {
            "time_sec": dataset.elapsed_sec,
            "actual": dataset.raw_x[:, evaluator.target_channel_indices],
            **{name: np.full(shape, np.nan, dtype=np.float32)
               for name in ("median", "crps", "lower_90", "upper_90")},
            "window_gate_scores": np.full(flags.shape, np.nan, dtype=np.float32),
        }
    for step in range(initialization_windows, len(dataset)):
        result = evaluator.predict_streaming_step(
            dataset=dataset, step_index=step, previous_z_selected=previous,
            window_gate_thresholds=thresholds, num_samples=num_samples,
            interval_levels=evaluator.config.streaming_evaluation_interval_levels,
            generator=generator, return_diagnostics=traces,
        )
        previous = result["selected_z"].detach()
        flags[step] = channel_flags(result, evaluator)
        if traces:
            tail = result["new_tail_start_offset"]
            indices = np.asarray(result["sample_indices"])[tail:]
            for name in ("median", "crps"):
                trace[name][indices] = np.asarray(result[name])[tail:]
            for bound in ("lower", "upper"):
                trace[f"{bound}_90"][indices] = np.asarray(result["intervals"]["90"][bound])[tail:]
            trace["window_gate_scores"][step] = [result["window_gate_scores"][name] for name in ("X", "F")]
        if step % 500 == 0:
            print(f"  {dataset.file_path.name}: window {step}/{len(dataset) - 1}", flush=True)
    return flags, trace


def count_file(dataset, truth, flags, seed, percentile, persistence_windows, initialization_windows=1):
    """Return RQ2-compatible counts and per-episode detections.

    Both potential ground truth and node predictions require rho consecutive
    windows. Only the threshold-reaching suffix is a true anomaly, as in RQ2.
    The actuator OR follows per-node persistence. Other persistent fault types
    are excluded from type-specific negatives; nonpersistent prefixes are negative.
    """
    assert 1 <= initialization_windows < len(dataset)
    assert flags.shape == (len(dataset), 2) and not flags[:initialization_windows].any()
    scored = np.arange(len(dataset)) >= initialization_windows
    potential = np.column_stack((truth["label"], *[truth["by_type"][name] for name in FAULT_TYPES]))
    event_masks = np.empty((len(dataset), len(truth["events"])), dtype=bool)
    for index, event in enumerate(truth["events"]):
        event_masks[:, index] = truth["by_event"][event["event_id"]]
    rows, episode_rows, alerts_by_persistence, truth_by_persistence = [], [], {}, {}
    for required in persistence_windows:
        true_labels = persistent_windows(potential, required, initialization_windows)
        truth_by_persistence[str(required)] = true_labels
        clean = scored & ~true_labels[:, 0]
        positives = {"clean": np.zeros(len(dataset), dtype=bool),
                     **{name: true_labels[:, index] for index, name in enumerate(TRUTH_NAMES)}}
        event_truth = persistent_windows(event_masks, required, initialization_windows)
        node_alerts = persistent_windows(flags, required, initialization_windows)
        alerts = np.column_stack((node_alerts, node_alerts.any(axis=1)))
        alerts_by_persistence[str(required)] = alerts
        for index, report in enumerate(REPORTS):
            episode_hits = {}
            for event_index, event in enumerate(truth["events"]):
                event_mask = event_truth[:, event_index]
                if not event_mask.any():
                    continue  # RQ2 excludes episodes too short to reach rho.
                detected = bool((alerts[:, index] & event_mask).any())
                episode_hits[event["event_id"]] = detected
                episode_rows.append({
                    "file": dataset.file_path.name, "seed": seed, "event_id": event["event_id"],
                    "fault_type": f"f{event['code']}", "start_s": event["start"], "end_s": event["end"],
                    "reported_sensor": report, "threshold_percentile": percentile,
                    "persistence": required, "detected": detected,
                })
            for fault_type, positive in positives.items():
                positive = scored & positive
                event_ids = [event["event_id"] for event in truth["events"]
                             if event["event_id"] in episode_hits
                             and (fault_type == "all" or fault_type == f"f{event['code']}")]
                rows.append({"file": dataset.file_path.name, **make_count_row(
                    experiment="persistence", seed=seed, anomaly_type=fault_type,
                    injected_sensor=f"actuator_{dataset.actuator}", reported_sensor=report,
                    threshold_percentile=percentile, persistence=required,
                    fault_windows=int(positive.sum()), clean_windows=int(clean.sum()),
                    fault_alerts=int((alerts[:, index] & positive).sum()),
                    clean_alerts=int((alerts[:, index] & clean).sum()),
                    episodes=len(event_ids), detected_episodes=sum(episode_hits[event_id] for event_id in event_ids),
                )})
    return rows, episode_rows, alerts_by_persistence, truth_by_persistence


def pool_files(rows):
    """Sum file counts within each seed before the existing RQ2 seed reducer."""
    groups = {}
    keys = ("experiment", "seed", "anomaly_type", "injected_sensor", "reported_sensor",
            "threshold_percentile", "persistence")
    for row in rows:
        key = tuple(row[name] for name in keys)
        if key not in groups:
            groups[key] = {name: row[name] for name in keys} | dict.fromkeys(COUNT_FIELDS, 0)
        for name in COUNT_FIELDS:
            groups[key][name] += row[name]
    return list(groups.values())


def paper_table(aggregate, percentiles, persistence_windows):
    """Use RQ2/RQ4's wide TPR/FPR layout, with measured fault-type rows."""
    lookup = {(row["reported_sensor"], row["anomaly_type"], row["threshold_percentile"], row["persistence"]): row
              for row in aggregate}
    assert len(lookup) == len(aggregate)
    rows = []
    for report in REPORTS:
        for fault_type in ("clean", "all", *FAULT_TYPES):
            row = {"node": report, "anomaly": fault_type}
            for percentile in percentiles:
                for required in persistence_windows:
                    counts = lookup[report, fault_type, percentile, required]
                    for label, metric in (("tpr", "pooled_fault_alert_rate"), ("fpr", "pooled_false_alert_rate")):
                        value = counts[metric]
                        row[f"p{percentile:g}_rho{required}_{label}_percent"] = None if value is None else 100 * value
            rows.append(row)
    return rows
