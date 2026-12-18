import unittest

import numpy as np
import torch

from RQ2.common import aggregate_seed_rows, corrupt_window, make_count_row
from RQ2.persistent_anomalies import (
    CorruptedStreamingDataset,
    PERSISTENCE_WINDOWS,
    _episodes_detected,
    _persistent_ground_truth,
    make_episode_schedule,
)
from RQ2.window_level_anomalies import make_window_schedule
from utils.anomaly_persistence import consecutive_persistence


class RQ2AnomalyTest(unittest.TestCase):
    def test_streaming_corruption_does_not_modify_the_base_dataset(self) -> None:
        class BaseDataset:
            mean = np.zeros(1, dtype=np.float32)
            std = np.ones(1, dtype=np.float32)
            normalize = False

            def __init__(self) -> None:
                self.items = [
                    {"x": torch.tensor([[1.0, 2.0]]), "regime": torch.tensor(0)},
                    {"x": torch.tensor([[3.0, 4.0]]), "regime": torch.tensor(0)},
                ]

            def __getitem__(self, index: int) -> dict:
                return self.items[index]

        base = BaseDataset()
        dataset = CorruptedStreamingDataset(
            base,
            episodes=[(1, 2)],
            channel_index=0,
            anomaly_type="positive_bias",
            regime_std=np.ones((5, 1), dtype=np.float32),
            rng=np.random.default_rng(0),
        )

        clean = dataset[0]
        corrupted = dataset[1]

        self.assertIs(clean["x"], base.items[0]["x"])
        self.assertIsNot(corrupted["x"], base.items[1]["x"])
        torch.testing.assert_close(base.items[1]["x"], torch.tensor([[3.0, 4.0]]))
        torch.testing.assert_close(corrupted["x"], torch.tensor([[5.0, 6.0]]))

    def test_window_schedule_is_reproducible_and_excludes_initial_window(self) -> None:
        first = make_window_schedule(dataset_length=20, chunk_length=8, seed=3)
        second = make_window_schedule(dataset_length=20, chunk_length=8, seed=3)

        self.assertEqual(first, second)
        self.assertTrue(all(1 <= len(indices) <= 2 for indices in first))
        self.assertTrue(all(0 not in indices for indices in first))

    def test_episode_schedule_is_reproducible_bounded_and_nonoverlapping(self) -> None:
        first = make_episode_schedule(100, seed=12, episodes_per_file=5)
        second = make_episode_schedule(100, seed=12, episodes_per_file=5)

        self.assertEqual(first, second)
        self.assertEqual(len(first), 5)
        self.assertTrue(all(1 <= start < stop <= 100 for start, stop in first))
        self.assertTrue(all(2 <= stop - start <= 15 for start, stop in first))
        self.assertTrue(
            all(
                left_stop <= right_start
                for (_, left_stop), (right_start, _) in zip(first, first[1:])
            )
        )

    def test_bias_is_applied_in_physical_units_before_renormalization(self) -> None:
        window = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
        regime_std = np.ones((5, 2), dtype=np.float32)
        changed = corrupt_window(
            window,
            channel_index=0,
            regime_id=2,
            anomaly_type="positive_bias",
            regime_std=regime_std,
            normalization_mean=np.asarray([10.0, 20.0]),
            normalization_std=np.asarray([2.0, 4.0]),
            normalized=True,
            rng=np.random.default_rng(0),
        )

        self.assertTrue(changed)
        # A +2 physical-unit bias is +1 after division by training std=2.
        torch.testing.assert_close(window[0], torch.tensor([1.0, 2.0]))
        torch.testing.assert_close(window[1], torch.tensor([2.0, 3.0]))

    def test_seed_aggregation_reports_pooled_and_between_seed_rates(self) -> None:
        rows = [
            make_count_row(
                experiment="window",
                seed=seed,
                anomaly_type="zero",
                injected_sensor="a",
                reported_sensor="a",
                threshold_percentile=99.0,
                persistence=1,
                fault_windows=10,
                clean_windows=20,
                fault_alerts=fault_alerts,
                clean_alerts=2,
            )
            for seed, fault_alerts in ((0, 5), (1, 7))
        ]

        result = aggregate_seed_rows(rows)[0]

        self.assertEqual(result["seed_count"], 2)
        self.assertEqual(result["pooled_fault_alert_rate"], 0.6)
        self.assertEqual(result["mean_fault_alert_rate"], 0.6)
        self.assertEqual(result["pooled_false_alert_rate"], 0.1)
        self.assertEqual(result["threshold_percentile"], 99.0)
        self.assertGreater(result["std_fault_alert_rate"], 0.0)

    def test_persistence_settings_include_raw_window_flags(self) -> None:
        self.assertEqual(PERSISTENCE_WINDOWS, (1, 2, 5, 10))

        raw = np.asarray(
            [[False, True], [True, True], [False, False]], dtype=bool
        )
        persistent, _, _ = consecutive_persistence(raw, required_steps=1)
        np.testing.assert_array_equal(persistent, raw)

    def test_ground_truth_is_labelled_only_after_reaching_persistence(self) -> None:
        sequence = "A" + "C" + "AA" + "C" + "AAAA" + "C" + "AAAAA"
        sequence += "CCCCC" + "AAAAAAA"
        effective = np.asarray([False] + [value == "A" for value in sequence])

        truth = _persistent_ground_truth(
            effective,
            target_count=4,
            injected_target_index=2,
            required_steps=5,
        )

        np.testing.assert_array_equal(np.flatnonzero(truth[:, 2]), [15, 25, 26, 27])
        self.assertEqual(int(truth.sum()), 4)
        self.assertFalse(truth[:, [0, 1, 3]].any())

    def test_episode_detection_requires_overlap_with_persistent_truth(self) -> None:
        effective = np.asarray([False, True, True, True, True, True])
        predicted = np.asarray([False, True, False, False, False, False])

        self.assertEqual(
            _episodes_detected(predicted, effective, [(1, 6)], required_steps=5),
            (1, 0),
        )
        predicted[-1] = True
        self.assertEqual(
            _episodes_detected(predicted, effective, [(1, 6)], required_steps=5),
            (1, 1),
        )

    def test_seed_aggregation_keeps_threshold_percentiles_separate(self) -> None:
        rows = [
            make_count_row(
                experiment="persistence",
                seed=0,
                anomaly_type="zero",
                injected_sensor="a",
                reported_sensor="a",
                threshold_percentile=percentile,
                persistence=1,
                fault_windows=10,
                clean_windows=20,
                fault_alerts=5,
                clean_alerts=2,
            )
            for percentile in (95.0, 99.0, 99.5)
        ]

        result = aggregate_seed_rows(rows)

        self.assertEqual(len(result), 3)
        self.assertEqual(
            [row["threshold_percentile"] for row in result],
            [95.0, 99.0, 99.5],
        )

    def test_short_episode_is_not_counted_for_longer_persistence(self) -> None:
        faults = np.asarray([False, True, True, False, True, True, True])
        alerts = np.asarray([False, False, True, False, False, False, True])
        episodes = [(1, 3), (4, 7)]

        valid, detected = _episodes_detected(alerts, faults, episodes, required_steps=3)

        self.assertEqual(valid, 1)
        self.assertEqual(detected, 1)


if __name__ == "__main__":
    unittest.main()
