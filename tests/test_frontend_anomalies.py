"""Live corruption must match RQ2 without rewriting already arrived samples."""

import unittest
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import torch

from frontend.anomalies import InjectionSettings, LiveAnomalyDataset
from RQ2.common import ANOMALY_TYPES, corrupt_window, stable_seed


class SmallStream:
    channels = ("rpm", "fuel", "unmonitored")
    window_samples = 4

    def __init__(self, stride=4, normalize=True):
        self.streaming_stride_samples = stride
        self.normalize = normalize
        self.mean = np.array([10, 20, 30], dtype=np.float32)
        self.std = np.array([2, 3, 4], dtype=np.float32)
        self.raw_x = np.arange(480, dtype=np.float32).reshape(-1, 3) + 1

    def __len__(self):
        return (len(self.raw_x) - self.window_samples) // self.streaming_stride_samples + 1

    def __getitem__(self, index):
        start = index * self.streaming_stride_samples
        indices = np.arange(start, start + self.window_samples)
        x = self.raw_x[indices].copy()
        if self.normalize:
            x = (x - self.mean) / self.std
        return {"x": torch.from_numpy(x.T.copy()), "regime": torch.tensor(index % 3),
                "sample_indices": torch.from_numpy(indices)}


class LiveAnomalyTest(unittest.TestCase):
    def make_dataset(self, *, base=None, **settings):
        scales = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float32)
        return LiveAnomalyDataset(
            base or SmallStream(), ("N", "F"), ("rpm", "fuel"),
            InjectionSettings(node="N", **settings), scales, seed=42,
        )

    def test_every_type_matches_rq2_and_leaves_other_channels_unchanged(self):
        for normalized in (False, True):
            for anomaly_type in ANOMALY_TYPES:
                with self.subTest(normalized=normalized, anomaly_type=anomaly_type):
                    base = SmallStream(normalize=normalized)
                    raw = base.raw_x.copy()
                    dataset = self.make_dataset(base=base, anomaly_type=anomaly_type, probability=1)
                    torch.testing.assert_close(dataset[0]["x"], base[0]["x"], rtol=0, atol=0)
                    expected = base[1]["x"].clone()
                    corrupt_window(
                        expected, channel_index=0, regime_id=1, anomaly_type=anomaly_type,
                        regime_std=dataset.regime_std, normalization_mean=base.mean,
                        normalization_std=base.std, normalized=normalized,
                        rng=np.random.default_rng(stable_seed(42, "noise")),
                    )
                    dataset.prepare(1)
                    torch.testing.assert_close(dataset[1]["x"], expected, rtol=0, atol=0)
                    self.assertEqual(dataset.injected, [True, False])
                    torch.testing.assert_close(dataset[1]["x"][1:], base[1]["x"][1:], rtol=0, atol=0)
                    np.testing.assert_array_equal(base.raw_x, raw)
                    np.testing.assert_array_equal(dataset.clean_observed([4, 5]), raw[[4, 5], :2])

    def test_zero_probability_and_off_preserve_exact_inputs(self):
        for settings in ({"anomaly_type": "gaussian", "probability": 0}, {"probability": 1}):
            dataset = self.make_dataset(**settings)
            for index in range(1, 5):
                dataset.prepare(index)
                self.assertEqual(dataset.injected, [False, False])
                torch.testing.assert_close(dataset[index]["x"], dataset.base[index]["x"], rtol=0, atol=0)

    def test_replay_schedule_is_repeatable_and_independent_of_noise_draws(self):
        zero = self.make_dataset(anomaly_type="zero", probability=0.2)
        noise = self.make_dataset(anomaly_type="gaussian", probability=0.2)
        replay = self.make_dataset(anomaly_type="gaussian", probability=0.2)
        flags = []
        for index in range(1, len(zero)):
            for dataset in (zero, noise, replay):
                dataset.prepare(index)
            self.assertEqual(zero.injected, noise.injected)
            torch.testing.assert_close(noise[index]["x"], replay[index]["x"], rtol=0, atol=0)
            flags.append(zero.injected[0])
        self.assertTrue(any(flags))
        self.assertFalse(all(flags))

    def test_episode_duration_and_start_regime_scale(self):
        dataset = self.make_dataset(anomaly_type="positive_bias", mode="episodes", duration=3, probability=0.5)
        dataset.schedule_rng = Mock()
        dataset.schedule_rng.random.side_effect = [0.0, 0.9, 0.0]
        for index in range(1, 6):
            dataset.prepare(index)
            self.assertEqual(dataset.injected[0], index != 4)
            if index <= 3:
                # Episode starts in regime 1: +2*4 physical units, /2 normalized.
                torch.testing.assert_close(dataset[index]["x"][0], dataset.base[index]["x"][0] + 4)
        self.assertEqual(dataset.schedule_rng.random.call_count, 3)

    def test_overlap_and_repeated_reads_never_redraw_corruption(self):
        dataset = self.make_dataset(base=SmallStream(stride=2), anomaly_type="gaussian", probability=1)
        initial = dataset[0]["x"].clone()
        dataset.prepare(1)
        first = dataset[1]["x"].clone()
        torch.testing.assert_close(first[:, :2], initial[:, 2:], rtol=0, atol=0)
        dataset.prepare(1)
        torch.testing.assert_close(dataset[1]["x"], first, rtol=0, atol=0)
        dataset.configure(replace(dataset.settings, anomaly_type="off"), dataset.regime_std)
        dataset.prepare(2)
        torch.testing.assert_close(dataset[2]["x"][:, :2], first[:, 2:], rtol=0, atol=0)
        torch.testing.assert_close(dataset[2]["x"][:, 2:], dataset.base[2]["x"][:, 2:], rtol=0, atol=0)
        self.assertEqual(dataset.injected, [False, False])

    def test_live_node_change_cancels_episode_without_changing_cached_window(self):
        dataset = self.make_dataset(anomaly_type="zero", mode="episodes", duration=10, probability=1)
        dataset.prepare(1)
        first = dataset[1]["x"].clone()
        self.assertEqual(dataset.episode_remaining, 9)
        dataset.configure(replace(dataset.settings, node="F"), dataset.regime_std)
        self.assertEqual(dataset.episode_remaining, 0)
        torch.testing.assert_close(dataset[1]["x"], first, rtol=0, atol=0)
        dataset.prepare(2)
        self.assertEqual(dataset.injected, [False, True])
        torch.testing.assert_close(dataset[2]["x"][0], dataset.base[2]["x"][0], rtol=0, atol=0)

    def test_ineffective_corruptions_are_not_positive_labels(self):
        dataset = self.make_dataset(anomaly_type="positive_bias", probability=1)
        dataset.regime_std.fill(0)
        dataset.prepare(1)
        self.assertEqual(dataset.injected, [False, False])
        torch.testing.assert_close(dataset[1]["x"], dataset.base[1]["x"], rtol=0, atol=0)
        self.assertEqual(dataset.attempted, [True, False])
        dataset.base.raw_x[:, 0] = 0
        dataset.configure(replace(dataset.settings, anomaly_type="zero"), dataset.regime_std)
        dataset.prepare(2)
        self.assertEqual(dataset.injected, [False, False])

    def test_invalid_settings(self):
        defaults = InjectionSettings("N")
        for payload in ({"probability": -0.1}, {"probability": float("nan")},
                        {"duration": 2.5}, {"duration": float("inf")},
                        {"node": "X"}, {"anomaly_type": "bogus"}, {"mode": "bogus"}):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                defaults.updated(payload, ("N", "F"))


if __name__ == "__main__":
    unittest.main()
