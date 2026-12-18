import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from utils.validation_regime_statistics import (
    compute_regime_channel_statistics,
    load_scaled_std,
    save_statistics,
)


class ValidationRegimeStatisticsTest(unittest.TestCase):
    def test_computes_population_std_and_scaled_std(self) -> None:
        values = np.asarray(
            [
                [1.0, 10.0],
                [3.0, 14.0],
                [2.0, 20.0],
                [4.0, 24.0],
                [3.0, 30.0],
                [5.0, 34.0],
                [4.0, 40.0],
                [6.0, 44.0],
                [5.0, 50.0],
                [7.0, 54.0],
            ]
        )
        regime_ids = np.repeat(np.arange(5), 2)

        result = compute_regime_channel_statistics(
            values,
            regime_ids,
            ["a", "b"],
            multiplier=2.0,
        )

        self.assertEqual(result["taxi_out"]["sample_count"], 2)
        self.assertEqual(result["taxi_out"]["channels"]["a"]["mean"], 2.0)
        self.assertEqual(result["taxi_out"]["channels"]["a"]["std"], 1.0)
        self.assertEqual(result["taxi_out"]["channels"]["a"]["scaled_std"], 2.0)
        self.assertEqual(result["taxi_out"]["channels"]["b"]["scaled_std"], 4.0)

    def test_saved_scales_can_be_loaded_in_requested_channel_order(self) -> None:
        values = np.vstack(
            [np.asarray([[0.0, 10.0], [2.0, 14.0]]) + regime for regime in range(5)]
        )
        regimes = np.repeat(np.arange(5), 2)
        statistics = compute_regime_channel_statistics(
            values, regimes, ["a", "b"], multiplier=2.0
        )
        artifact = {
            "channel_order": ["a", "b"],
            "regimes": statistics,
        }

        with tempfile.TemporaryDirectory() as temporary_dir:
            path = save_statistics(Path(temporary_dir) / "stats.json", artifact)
            scales = load_scaled_std(path, ["b", "a"])
            parsed = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(parsed["channel_order"], ["a", "b"])
        np.testing.assert_array_equal(
            scales,
            np.tile(np.asarray([[4.0, 2.0]], dtype=np.float32), (5, 1)),
        )


if __name__ == "__main__":
    unittest.main()
