"""Chunk-based RQ2 window-level anomaly evaluation."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import torch

from data import WRStateSpaceDataset
from RQ2.common import (
    ANOMALY_TYPES,
    aggregate_seed_rows,
    channel_flags,
    corrupt_window,
    make_count_row,
    stable_seed,
)


def make_window_schedule(
    dataset_length: int,
    chunk_length: int,
    seed: int,
) -> list[list[int]]:
    """Choose 1..25% non-initial windows independently in every chunk."""

    if chunk_length < 2:
        raise ValueError("Window anomaly evaluation requires chunk_length >= 2")
    maximum = max(1, int(np.floor(0.25 * chunk_length)))
    maximum = min(maximum, chunk_length - 1)
    rng = np.random.default_rng(stable_seed(seed, "window_schedule"))
    schedule = []
    eligible = np.arange(1, chunk_length, dtype=np.int64)
    for _ in range(dataset_length):
        count = int(rng.integers(1, maximum + 1))
        schedule.append(
            sorted(rng.choice(eligible, size=count, replace=False).tolist())
        )
    return schedule


def _test_dataset(evaluator) -> WRStateSpaceDataset:
    config = evaluator.config
    return WRStateSpaceDataset(
        data_dir=config.data_dir,
        boundaries_csv=config.boundaries_csv,
        split="test",
        sample_rate_hz=config.sample_rate_hz,
        window_seconds=config.window_seconds,
        stride_seconds=config.stride_seconds,
        chunk_length=config.chunk_length,
        regular_chunk_stride=config.regular_chunk_stride,
        transition_chunk_stride=config.transition_chunk_stride,
        oversample_transitions=False,
        graph_config=config.graph_path,
        normalize=config.normalize,
        channel_mean=evaluator.train_dataset.mean,
        channel_std=evaluator.train_dataset.std,
    )


@torch.no_grad()
def _evaluate_scenario(
    *,
    evaluator,
    dataset: WRStateSpaceDataset,
    schedule: list[list[int]],
    regime_std: np.ndarray,
    seed: int,
    anomaly_type: str,
    injected_sensor: str | None,
    thresholds: dict[str, float],
    threshold_percentile: float,
    num_samples: int,
) -> list[dict]:
    target_count = len(evaluator.target_channel_names)
    fault_windows = np.zeros(target_count, dtype=np.int64)
    clean_windows = np.zeros(target_count, dtype=np.int64)
    fault_alerts = np.zeros(target_count, dtype=np.int64)
    clean_alerts = np.zeros(target_count, dtype=np.int64)
    skipped = 0
    channel_index = (
        None if injected_sensor is None else evaluator.channels.index(injected_sensor)
    )
    corruption_rng = np.random.default_rng(
        stable_seed(seed, "window_corruption", injected_sensor, anomaly_type)
    )
    generator = evaluator.new_sampling_generator(
        seed_offset=stable_seed(seed, "window_model")
    )
    selected_by_chunk = [set(indices) for indices in schedule]

    for chunk_index in range(len(dataset)):
        item = dataset[chunk_index]
        x = item["x"].clone()
        regimes = item["regime"]
        centers = item["center_sec"]
        effective_fault = np.zeros(dataset.chunk_length, dtype=bool)
        if channel_index is not None:
            for window_index in selected_by_chunk[chunk_index]:
                changed = corrupt_window(
                    x[window_index],
                    channel_index=channel_index,
                    regime_id=int(regimes[window_index]),
                    anomaly_type=anomaly_type,
                    regime_std=regime_std,
                    normalization_mean=dataset.mean,
                    normalization_std=dataset.std,
                    normalized=dataset.normalize,
                    rng=corruption_rng,
                )
                effective_fault[window_index] = changed
                skipped += int(not changed)

        previous_z = evaluator.encode_observed_sequence(
            x[0:1], regime=regimes[0:1]
        ).detach()
        for window_index in range(1, dataset.chunk_length):
            result = evaluator.gated_encoded_transition(
                x_current=x[window_index : window_index + 1],
                previous_z_selected=previous_z,
                current_regime=regimes[window_index : window_index + 1],
                current_center_sec=centers[window_index : window_index + 1],
                window_gate_thresholds=thresholds,
                tail_samples=dataset.stride_samples,
                num_samples=num_samples,
                interval_levels=evaluator.config.streaming_evaluation_interval_levels,
                generator=generator,
            )
            previous_z = result["selected_z"].detach()
            flags = channel_flags(result, evaluator)
            if effective_fault[window_index]:
                fault_windows += 1
                fault_alerts += flags
            else:
                clean_windows += 1
                clean_alerts += flags

    injected_label = injected_sensor or "none"
    rows = []
    for index, reported_sensor in enumerate(evaluator.target_channel_names):
        rows.append(
            make_count_row(
                experiment="window",
                seed=seed,
                anomaly_type=anomaly_type,
                injected_sensor=injected_label,
                reported_sensor=reported_sensor,
                threshold_percentile=threshold_percentile,
                persistence=1,
                fault_windows=int(fault_windows[index]),
                clean_windows=int(clean_windows[index]),
                fault_alerts=int(fault_alerts[index]),
                clean_alerts=int(clean_alerts[index]),
                skipped_windows=skipped,
            )
        )
    return rows


def run_window_experiment(
    *,
    evaluator,
    regime_std: np.ndarray,
    thresholds: dict[str, float],
    threshold_percentile: float,
    seeds: Sequence[int],
    num_samples: int,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict:
    dataset = _test_dataset(evaluator)
    seed_rows: list[dict] = []
    schedules: dict[str, list[dict]] = {}
    for seed in seeds:
        print(
            f"Window-level anomalies at threshold percentile "
            f"{threshold_percentile:g}: seed {seed}"
        )
        schedule = make_window_schedule(len(dataset), dataset.chunk_length, seed)
        schedules[str(seed)] = [
            {
                "chunk_index": chunk_index,
                "run_id": dataset.runs[run_index]["run_id"],
                "first_window": int(first_window),
                "anomalous_windows": anomalous_windows,
            }
            for chunk_index, (
                (run_index, first_window),
                anomalous_windows,
            ) in enumerate(zip(dataset.chunks, schedule, strict=True))
        ]
        seed_rows.extend(
            _evaluate_scenario(
                evaluator=evaluator,
                dataset=dataset,
                schedule=schedule,
                regime_std=regime_std,
                seed=seed,
                anomaly_type="clean",
                injected_sensor=None,
                thresholds=thresholds,
                threshold_percentile=threshold_percentile,
                num_samples=num_samples,
            )
        )
        for injected_sensor in evaluator.target_channel_names:
            for anomaly_type in ANOMALY_TYPES:
                seed_rows.extend(
                    _evaluate_scenario(
                        evaluator=evaluator,
                        dataset=dataset,
                        schedule=schedule,
                        regime_std=regime_std,
                        seed=seed,
                        anomaly_type=anomaly_type,
                        injected_sensor=injected_sensor,
                        thresholds=thresholds,
                        threshold_percentile=threshold_percentile,
                        num_samples=num_samples,
                    )
                )
        if progress_callback is not None:
            progress_callback(len(schedules), len(seeds))
    return {
        "seed_rows": seed_rows,
        "aggregate_rows": aggregate_seed_rows(seed_rows),
        "schedules": schedules,
    }
