"""Streaming RQ2 persistent-anomaly evaluation."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from RQ2.common import (
    ANOMALY_TYPES,
    aggregate_seed_rows,
    channel_flags,
    corrupt_window,
    make_count_row,
    stable_seed,
)
from utils.anomaly_persistence import consecutive_persistence


PERSISTENCE_WINDOWS = (1, 2, 5, 10)
MIN_EPISODE_LENGTH = 2
MAX_EPISODE_LENGTH = 15


def make_episode_schedule(
    n_windows: int,
    seed: int,
    episodes_per_file: int,
) -> list[tuple[int, int]]:
    """Generate non-overlapping [start, stop) fault episodes after window zero."""

    if episodes_per_file < 1:
        raise ValueError("episodes_per_file must be >= 1")
    if n_windows <= MIN_EPISODE_LENGTH:
        raise ValueError("A stream is too short for a persistent anomaly")
    rng = np.random.default_rng(seed)
    candidates = []
    for _ in range(10_000):
        length = int(
            rng.integers(
                MIN_EPISODE_LENGTH,
                min(MAX_EPISODE_LENGTH, n_windows - 1) + 1,
            )
        )
        start = int(rng.integers(1, n_windows - length + 1))
        stop = start + length
        if all(
            stop <= old_start or start >= old_stop for old_start, old_stop in candidates
        ):
            candidates.append((start, stop))
            if len(candidates) == episodes_per_file:
                return sorted(candidates)
    raise RuntimeError(
        f"Could not place {episodes_per_file} non-overlapping episodes in {n_windows} windows"
    )


class CorruptedStreamingDataset:
    """Apply scheduled corruption when a streaming window is materialized."""

    def __init__(
        self,
        base,
        *,
        episodes: list[tuple[int, int]],
        channel_index: int | None,
        anomaly_type: str,
        regime_std: np.ndarray,
        rng: np.random.Generator,
    ) -> None:
        self.base = base
        self.channel_index = channel_index
        self.anomaly_type = anomaly_type
        self.regime_std = regime_std
        self.rng = rng
        self.episode_by_window: dict[int, tuple[int, int, int]] = {}
        if channel_index is not None:
            for episode_index, (start, stop) in enumerate(episodes):
                start_regime = int(base[start]["regime"])
                for window_index in range(start, stop):
                    self.episode_by_window[window_index] = (
                        episode_index,
                        start_regime,
                        stop - start,
                    )
        self.changed_by_window: dict[int, bool] = {}

    def __len__(self):
        return len(self.base)

    def __getattr__(self, name):
        return getattr(self.base, name)

    def __getitem__(self, index):
        item = dict(self.base[index])
        episode = self.episode_by_window.get(index)
        if episode is not None and self.channel_index is not None:
            item["x"] = item["x"].clone()
            _, start_regime, _ = episode
            self.changed_by_window[index] = corrupt_window(
                item["x"],
                channel_index=self.channel_index,
                regime_id=start_regime,
                anomaly_type=self.anomaly_type,
                regime_std=self.regime_std,
                normalization_mean=self.base.mean,
                normalization_std=self.base.std,
                normalized=self.base.normalize,
                rng=self.rng,
            )
        return item


def _episodes_detected(
    persistent_flags: np.ndarray,
    effective_mask: np.ndarray,
    episodes: list[tuple[int, int]],
    required_steps: int,
) -> tuple[int, int]:
    valid = 0
    detected = 0
    for start, stop in episodes:
        episode_mask = effective_mask[start:stop]
        persistent_fault, _, _ = consecutive_persistence(
            episode_mask[:, None], required_steps=required_steps
        )
        eligible_fault = persistent_fault[:, 0]
        if not eligible_fault.any():
            continue
        valid += 1
        detected += int((persistent_flags[start:stop] & eligible_fault).any())
    return valid, detected


def _persistent_ground_truth(
    effective_mask: np.ndarray,
    *,
    target_count: int,
    injected_target_index: int | None,
    required_steps: int,
) -> np.ndarray:
    """Label only the threshold-reaching portion of an injected fault run."""

    truth = np.zeros((len(effective_mask), target_count), dtype=bool)
    if injected_target_index is None:
        return truth
    persistent, _, _ = consecutive_persistence(
        effective_mask[1:, None], required_steps=required_steps
    )
    truth[1:, injected_target_index] = persistent[:, 0]
    return truth


def _evaluate_file(
    *,
    evaluator,
    base_dataset,
    episodes: list[tuple[int, int]],
    regime_std: np.ndarray,
    seed: int,
    file_index: int,
    anomaly_type: str,
    injected_sensor: str | None,
    thresholds: dict[str, float],
    num_samples: int,
) -> dict[int, dict[str, np.ndarray | int]]:
    channel_index = (
        None if injected_sensor is None else evaluator.channels.index(injected_sensor)
    )
    injected_target_index = (
        None
        if injected_sensor is None
        else evaluator.target_channel_names.index(injected_sensor)
    )
    dataset = CorruptedStreamingDataset(
        base_dataset,
        episodes=episodes,
        channel_index=channel_index,
        anomaly_type=anomaly_type,
        regime_std=regime_std,
        rng=np.random.default_rng(
            stable_seed(
                seed, "persistent_corruption", file_index, injected_sensor, anomaly_type
            )
        ),
    )
    generator = evaluator.new_sampling_generator(
        seed_offset=stable_seed(seed, "persistent_model", file_index)
    )
    initialized = evaluator.initialize_streaming_step(dataset)
    previous_z = initialized["selected_z"].detach()
    raw_flags = np.zeros(
        (len(dataset), len(evaluator.target_channel_names)), dtype=bool
    )
    for step_index in range(1, len(dataset)):
        result = evaluator.predict_streaming_step(
            dataset=dataset,
            step_index=step_index,
            previous_z_selected=previous_z,
            window_gate_thresholds=thresholds,
            num_samples=num_samples,
            interval_levels=evaluator.config.streaming_evaluation_interval_levels,
            generator=generator,
            return_diagnostics=False,
        )
        previous_z = result["selected_z"].detach()
        raw_flags[step_index] = channel_flags(result, evaluator)

    effective_mask = np.zeros(len(dataset), dtype=bool)
    for index, changed in dataset.changed_by_window.items():
        effective_mask[index] = changed
    output = {}
    for required in PERSISTENCE_WINDOWS:
        persistent_predictions, _, _ = consecutive_persistence(
            raw_flags[1:], required_steps=required
        )
        padded_predictions = np.zeros_like(raw_flags)
        padded_predictions[1:] = persistent_predictions
        persistent_truth = _persistent_ground_truth(
            effective_mask,
            target_count=len(evaluator.target_channel_names),
            injected_target_index=injected_target_index,
            required_steps=required,
        )
        episodes_total = np.zeros(len(evaluator.target_channel_names), dtype=np.int64)
        episodes_detected = np.zeros(
            len(evaluator.target_channel_names), dtype=np.int64
        )
        if injected_target_index is not None:
            valid, detected = _episodes_detected(
                padded_predictions[:, injected_target_index],
                effective_mask,
                episodes,
                required,
            )
            episodes_total[injected_target_index] = valid
            episodes_detected[injected_target_index] = detected
        output[required] = {
            "fault_windows": persistent_truth.sum(axis=0),
            "clean_windows": (~persistent_truth[1:]).sum(axis=0),
            "fault_alerts": (padded_predictions & persistent_truth).sum(axis=0),
            "clean_alerts": (
                padded_predictions[1:] & (~persistent_truth[1:])
            ).sum(axis=0),
            "episodes": episodes_total,
            "detected_episodes": episodes_detected,
            "skipped_windows": int(
                sum(not changed for changed in dataset.changed_by_window.values())
            ),
        }
    return output


def run_persistence_experiment(
    *,
    evaluator,
    regime_std: np.ndarray,
    thresholds: dict[str, float],
    threshold_percentile: float,
    seeds: Sequence[int],
    num_samples: int,
    episodes_per_file: int,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict:
    test_files = sorted((evaluator.config.data_dir / "test").glob("*.txt"))
    if not test_files:
        raise FileNotFoundError("No test telemetry files were found")
    base_datasets = [
        evaluator.make_streaming_dataset(
            path, streaming_stride_samples=evaluator.transition_stride_samples
        )
        for path in test_files
    ]

    seed_rows: list[dict] = []
    schedules: dict[str, dict[str, list[list[int]]]] = {}
    scenarios = [("clean", None)] + [
        (anomaly_type, sensor)
        for sensor in evaluator.target_channel_names
        for anomaly_type in ANOMALY_TYPES
    ]
    for seed in seeds:
        print(
            f"Persistent anomalies at threshold percentile "
            f"{threshold_percentile:g}: seed {seed}"
        )
        file_schedules = {
            path.name: make_episode_schedule(
                len(dataset),
                stable_seed(seed, "episode_schedule", path.name),
                episodes_per_file,
            )
            for path, dataset in zip(test_files, base_datasets, strict=True)
        }
        schedules[str(seed)] = {
            name: [list(episode) for episode in episodes]
            for name, episodes in file_schedules.items()
        }
        for anomaly_type, injected_sensor in scenarios:
            totals = {
                required: {
                    field: np.zeros(len(evaluator.target_channel_names), dtype=np.int64)
                    for field in (
                        "fault_windows",
                        "clean_windows",
                        "fault_alerts",
                        "clean_alerts",
                        "episodes",
                        "detected_episodes",
                    )
                }
                for required in PERSISTENCE_WINDOWS
            }
            skipped = 0
            for file_index, (path, dataset) in enumerate(
                zip(test_files, base_datasets, strict=True)
            ):
                result = _evaluate_file(
                    evaluator=evaluator,
                    base_dataset=dataset,
                    episodes=(
                        [] if injected_sensor is None else file_schedules[path.name]
                    ),
                    regime_std=regime_std,
                    seed=seed,
                    file_index=file_index,
                    anomaly_type=anomaly_type,
                    injected_sensor=injected_sensor,
                    thresholds=thresholds,
                    num_samples=num_samples,
                )
                for required in PERSISTENCE_WINDOWS:
                    for field in totals[required]:
                        totals[required][field] += result[required][field]
                skipped += int(result[PERSISTENCE_WINDOWS[0]]["skipped_windows"])

            for required in PERSISTENCE_WINDOWS:
                for channel_index, reported_sensor in enumerate(
                    evaluator.target_channel_names
                ):
                    seed_rows.append(
                        make_count_row(
                            experiment="persistence",
                            seed=seed,
                            anomaly_type=anomaly_type,
                            injected_sensor=injected_sensor or "none",
                            reported_sensor=reported_sensor,
                            threshold_percentile=threshold_percentile,
                            persistence=required,
                            fault_windows=int(
                                totals[required]["fault_windows"][channel_index]
                            ),
                            clean_windows=int(
                                totals[required]["clean_windows"][channel_index]
                            ),
                            fault_alerts=int(
                                totals[required]["fault_alerts"][channel_index]
                            ),
                            clean_alerts=int(
                                totals[required]["clean_alerts"][channel_index]
                            ),
                            episodes=int(totals[required]["episodes"][channel_index]),
                            detected_episodes=int(
                                totals[required]["detected_episodes"][channel_index]
                            ),
                            skipped_windows=skipped,
                        )
                    )
        if progress_callback is not None:
            progress_callback(len(schedules), len(seeds))
    return {
        "seed_rows": seed_rows,
        "aggregate_rows": aggregate_seed_rows(seed_rows),
        "schedules": schedules,
    }
