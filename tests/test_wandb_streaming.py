import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from utils.wandb_logger import log_wandb_metrics, log_wandb_streaming_evaluation
from utils.plotter import streaming_node_reconstruction_figure
from matplotlib import pyplot as plt


class FakeTable:
    def __init__(self, columns):
        self.columns = list(columns)
        self.rows = []

    def add_data(self, *values):
        self.rows.append(values)


class FakeRun:
    def __init__(self):
        self.logged = []
        self.summary = {}

    def log(self, payload):
        self.logged.append(payload)


class WandbStreamingTest(unittest.TestCase):
    def test_logs_six_persistent_flag_count_rows(self) -> None:
        run = FakeRun()
        experiment = SimpleNamespace(wandb_run=run)
        predictor_result = {
            "split": "test",
            "target_names": ("R", "D"),
            "metrics": {
                "standardized_crps": 0.5,
                "masked_reconstruction_mse": 2.0,
            },
        }
        rollout_results = {}
        for index, percentile in enumerate((95.0, 99.0, 99.5), start=1):
            rollout_results[f"{percentile:g}"] = {
                "threshold_percentile": percentile,
                "persistence_windows": (5, 10),
                "metrics": {
                    "standardized_crps": 0.1 * index,
                    "masked_reconstruction_mse": float(index),
                },
                "anomaly_flag_counts": {
                    "5": {
                        "by_target": {"R": index, "D": index + 1},
                        "total_node_flags": 2 * index + 1,
                        "any_target_flagged_windows": index + 1,
                    },
                    "10": {
                        "by_target": {"R": index + 2, "D": index + 3},
                        "total_node_flags": 2 * index + 5,
                        "any_target_flagged_windows": index + 3,
                    },
                },
            }

        fake_wandb = SimpleNamespace(Table=FakeTable)
        with patch.dict(sys.modules, {"wandb": fake_wandb}):
            log_wandb_streaming_evaluation(
                experiment=experiment,
                result=predictor_result,
                epoch=9,
                include_file_plots=False,
                rollout_results=rollout_results,
            )

        table = run.logged[0]["01_streaming/test_gated_anomaly_flag_counts"]
        self.assertEqual(len(table.rows), 6)
        self.assertEqual(
            [(row[2], row[3]) for row in table.rows],
            [(95.0, 5), (95.0, 10), (99.0, 5), (99.0, 10), (99.5, 5), (99.5, 10)],
        )
        self.assertEqual(table.rows[0][4:], (1, 2, 3, 2))

    def test_logs_one_gated_reconstruction_table_per_node(self) -> None:
        run = FakeRun()
        experiment = SimpleNamespace(
            wandb_run=run,
            masked_reconstruction_node_names=("B", "C"),
            node_specs=(
                SimpleNamespace(name="B", channels=("b", "b_aux")),
                SimpleNamespace(name="C", channels=("c",)),
            ),
        )
        predictor_result = {
            "split": "test",
            "metrics": {
                "crps": 1.0,
                "standardized_crps": 0.5,
                "masked_reconstruction_mse": 2.0,
                "coverage_50": 0.5,
                "coverage_90": 0.9,
                "b/crps": 0.25,
                "b/crps_file_macro": 0.3,
                "files": 1,
            },
        }
        file_result = {
            "file": "flight.txt",
            "time_sec": np.arange(4, dtype=np.float32),
            "actual": np.zeros((4, 3), dtype=np.float32),
            "median": np.ones((4, 3), dtype=np.float32),
            "initialization_samples": 2,
            "scored_windows": 2,
            "scored_time_samples": 2,
        }
        rollout_result = {
            "target_names": ("b", "b_aux", "c"),
            "metrics": {
                "crps": 0.75,
                "standardized_crps": 0.4,
                "masked_reconstruction_mse": 1.5,
                "coverage_90": 0.85,
                "c/crps": 0.2,
            },
            "files": [file_result],
        }
        fake_wandb = SimpleNamespace(
            Table=FakeTable,
            Image=lambda figure: SimpleNamespace(figure=figure),
        )
        figures = []
        plot_calls = []

        def fake_plot(**kwargs):
            plot_calls.append(
                (
                    kwargs["node_name"],
                    kwargs["target_indices"],
                    kwargs["channel_names"],
                    kwargs["file_result"] is file_result,
                )
            )
            figure = plt.figure()
            figures.append(figure)
            return figure

        with patch.dict(sys.modules, {"wandb": fake_wandb}), patch(
            "utils.wandb_logger.streaming_node_reconstruction_figure",
            side_effect=fake_plot,
        ):
            log_wandb_streaming_evaluation(
                experiment=experiment,
                result=predictor_result,
                epoch=7,
                include_file_plots=True,
                rollout_result=rollout_result,
            )

        self.assertEqual(len(run.logged), 1)
        payload = run.logged[0]
        table_keys = {
            key for key in payload if key.startswith("01_streaming/")
        }
        self.assertEqual(
            table_keys,
            {
                "01_streaming/test_B_gated_reconstruction_files",
                "01_streaming/test_C_gated_reconstruction_files",
            },
        )
        self.assertNotIn(
            "01_streaming/test_masked_reconstruction_files",
            payload,
        )
        self.assertEqual(payload["streaming_test/standardized_crps"], 0.5)
        self.assertEqual(payload["streaming_test/b/crps"], 0.25)
        self.assertNotIn("streaming_test/crps", payload)
        self.assertNotIn("streaming_test/coverage_50", payload)
        self.assertNotIn("streaming_test/b/crps_file_macro", payload)
        self.assertNotIn("streaming_test/files", payload)
        self.assertFalse(any(key.startswith("00_important/") for key in payload))
        self.assertEqual(
            run.summary["streaming_test/standardized_crps"],
            0.5,
        )
        self.assertNotIn("streaming_test/coverage_50", run.summary)
        self.assertEqual(
            plot_calls,
            [
                ("B", (0, 1), ("b", "b_aux"), True),
                ("C", (2,), ("c",), True),
            ],
        )
        for key in table_keys:
            self.assertEqual(len(payload[key].rows), 1)
        for figure in figures:
            self.assertFalse(plt.fignum_exists(figure.number))

    def test_epoch_logging_keeps_only_essential_metrics(self) -> None:
        run = FakeRun()
        phase = SimpleNamespace(
            name="full_vae",
            epoch_in_phase=3,
            reconstruction_weight=1.0,
            z_kl_beta=0.01,
            epsilon_kl_beta=0.02,
            masked_reconstruction_weight=0.5,
            masked_first_difference_weight=0.25,
            masked_target_z_kl_weight=0.1,
        )
        experiment = SimpleNamespace(
            wandb_run=run,
            curriculum_phase=lambda epoch: phase,
        )

        log_wandb_metrics(
            experiment=experiment,
            split="train",
            metrics={
                "loss": 1.0,
                "recon_loss": 0.5,
                "z_kl": 0.2,
                "epsilon_kl": 0.3,
                "masked_recon_loss": 0.4,
                "masked_first_difference_loss": 0.35,
                "masked_target_z_kl": 0.1,
                "z_mean": 123.0,
                "flow_scale_max": 456.0,
            },
            epoch=7,
        )

        self.assertEqual(len(run.logged), 1)
        payload = run.logged[0]
        for name in (
            "loss",
            "recon_loss",
            "z_kl",
            "epsilon_kl",
            "masked_recon_loss",
            "masked_first_difference_loss",
            "masked_target_z_kl",
        ):
            self.assertIn(f"train/{name}", payload)
        self.assertNotIn("train/z_mean", payload)
        self.assertNotIn("train/flow_scale_max", payload)
        self.assertFalse(any(key.startswith("00_losses/") for key in payload))
        self.assertEqual(
            payload["curriculum/effective_reconstruction_weight"],
            1.0,
        )
        self.assertEqual(
            payload["curriculum/effective_masked_first_difference_weight"],
            0.25,
        )

    def test_node_figure_contains_only_selected_reconstruction_signals(self) -> None:
        file_result = {
            "file": "flight.txt",
            "time_sec": np.arange(4, dtype=np.float32),
            "actual": np.asarray(
                [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]],
                dtype=np.float32,
            ),
            "median": np.asarray(
                [[1.5, 11.0], [2.5, 21.0], [3.5, 31.0], [4.5, 41.0]],
                dtype=np.float32,
            ),
            "initialization_samples": 2,
        }
        figure = streaming_node_reconstruction_figure(
            file_result=file_result,
            target_indices=(1,),
            channel_names=("c",),
            node_name="C",
            split="test",
            epoch=2,
        )
        try:
            self.assertEqual(len(figure.axes), 1)
            self.assertEqual(len(figure.axes[0].lines), 2)
            np.testing.assert_allclose(
                figure.axes[0].lines[0].get_ydata(),
                file_result["actual"][:, 1],
            )
            np.testing.assert_allclose(
                figure.axes[0].lines[1].get_ydata(),
                file_result["median"][:, 1],
            )
        finally:
            plt.close(figure)


if __name__ == "__main__":
    unittest.main()
