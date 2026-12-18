import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from utils.anomaly_persistence import consecutive_persistence
from utils.masked_reconstruction_eval import (
    MaskedReconstructionEvaluator,
    new_tail_crps,
    new_tail_median_score,
    scale_normalized_crps,
)
from utils.numerical_checks import NonFiniteTensorError, assert_finite, numerical_context
from utils.streaming_evaluation import (
    _anomaly_flag_counts_from_window_flags,
    _evaluate_gated_rollout_file,
    _evaluate_streaming_file,
    _checked_file_metrics,
)


class DummyEncoder:
    def __call__(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        batch, windows = x.shape[:2]
        return {"mu_epsilon": x.new_zeros(batch, windows, 3, 1)}


class DummyFlow:
    node_names = ("A", "B", "L", "C")
    observed_node_index = {"A": 0, "B": 1, "C": 2}

    def __init__(self) -> None:
        self.contexts: dict[str, torch.Tensor] = {}

    def transition_node(
        self,
        node_name: str,
        epsilon: torch.Tensor,
        current_states: torch.Tensor,
        previous_state: torch.Tensor,
        regime: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        self.contexts[node_name] = current_states.clone()
        if node_name == "A":
            z = epsilon.new_full(epsilon.shape, 10.0)
        elif node_name == "B":
            z = epsilon.new_full(epsilon.shape, 20.0)
        else:
            # C exposes which recomputed deterministic state reached the child.
            z = current_states[:, 2, :] + 100.0
        return {"z": z}

    def transition_deterministic_node(
        self,
        node_name: str,
        current_states: torch.Tensor,
        previous_state: torch.Tensor,
        regime: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        self.contexts[node_name] = current_states.clone()
        return {"z": current_states[:, 1, :] + 50.0}


class DummyPrior:
    condition_on_elapsed_time = False

    def __init__(self) -> None:
        self.contexts: dict[str, torch.Tensor] = {}

    def transition_node(
        self,
        node_name: str,
        current_states: torch.Tensor,
        previous_state: torch.Tensor,
        regime: torch.Tensor | None = None,
        center_sec: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        self.contexts[node_name] = current_states.clone()
        value = -2.0 if node_name == "B" else -3.0
        return {
            "mean": current_states.new_full(previous_state.shape, value),
            "logvar": current_states.new_full(previous_state.shape, -100.0),
        }


class DummyDecoder:
    def decode_node(self, node_name: str, z: torch.Tensor) -> torch.Tensor:
        return z.new_zeros(z.shape[0], z.shape[1], 1, 2)


def make_evaluator() -> MaskedReconstructionEvaluator:
    evaluator = MaskedReconstructionEvaluator.__new__(MaskedReconstructionEvaluator)
    evaluator.device = torch.device("cpu")
    evaluator.config = SimpleNamespace(
        latent_dim=1,
        normalize=False,
        scm_condition_on_regime=False,
    )
    evaluator.node_specs = [
        SimpleNamespace(
            name="A", channels=("a",), channel_indices=(0,), is_observed=True
        ),
        SimpleNamespace(
            name="B", channels=("b",), channel_indices=(1,), is_observed=True
        ),
        SimpleNamespace(
            name="L", channels=(), channel_indices=(), is_observed=False
        ),
        SimpleNamespace(
            name="C", channels=("c",), channel_indices=(2,), is_observed=True
        ),
    ]
    evaluator.target_node_names = ("B", "C")
    evaluator.target_channel_names = ("b", "c")
    evaluator.train_dataset = SimpleNamespace(
        window_samples=2,
        mean=np.zeros(3, dtype=np.float32),
        std=np.ones(3, dtype=np.float32),
    )
    evaluator.encoder = DummyEncoder()
    evaluator.affine_scm_flow = DummyFlow()
    evaluator.temporal_prior = DummyPrior()
    evaluator.decoder = DummyDecoder()
    return evaluator


def run_gate(thresholds: dict[str, float]) -> tuple[MaskedReconstructionEvaluator, dict]:
    evaluator = make_evaluator()
    result = evaluator.gated_encoded_transition(
        x_current=torch.zeros(1, 3, 2),
        previous_z_selected=torch.zeros(1, 4, 1),
        current_regime=None,
        current_center_sec=None,
        window_gate_thresholds=thresholds,
        tail_samples=1,
        num_samples=2,
        interval_levels=(0.5,),
        generator=torch.Generator().manual_seed(1),
    )
    return evaluator, result


class GatedStreamingTest(unittest.TestCase):
    def test_nonfinite_tensor_reports_earliest_window_and_node(self):
        values = torch.zeros(4, 2, 3)
        values[1, 1, 2] = float("nan")
        values[3, 0, 0] = float("inf")
        with self.assertRaisesRegex(NonFiniteTensorError, "tensor=posterior_z; node=F") as raised:
            with numerical_context("daily.txt", 64):
                assert_finite(values, "posterior_z", ("X", "F"))
        self.assertIn("window=65 (zero-based)", raised.exception.__notes__[0])
        self.assertIn("file=daily.txt", raised.exception.__notes__[0])

    def test_nan_crps_cannot_accept_a_measurement(self):
        def invalid_score(samples, observed, **kwargs):
            return torch.zeros_like(observed), torch.full_like(observed, float("nan"))

        with patch("utils.masked_reconstruction_eval.scale_normalized_crps", side_effect=invalid_score):
            with self.assertRaisesRegex(NonFiniteTensorError, "tensor=normalized_crps; node=B"):
                run_gate({"b": 1., "c": 1.})

    def test_gate_does_not_compute_unused_squared_prediction_error(self):
        class LargeFiniteDecoder:
            def decode_node(self, node_name, z):
                return z.new_full((z.shape[0], z.shape[1], 1, 2), 2e19)

        with patch.object(DummyDecoder, 'decode_node', new=LargeFiniteDecoder.decode_node):
            _, result = run_gate({"b": 1., "c": 1.})
        self.assertTrue(all(result["gated_node_flags"].values()))
        self.assertTrue(torch.isfinite(result["selected_z"]).all())
        self.assertTrue(torch.isfinite(result["crps"]).all())
        self.assertTrue(torch.isfinite(result["median"]).all())

    def test_file_metrics_check_scored_samples_and_square_overflow(self):
        evaluator = SimpleNamespace(
            target_channel_names=("sensor",), target_channel_indices=(0,),
            node_specs=(SimpleNamespace(name="F", channel_indices=(0,)),),
        )
        # The warm-up and incomplete trailing samples legitimately have no scores.
        predicted = np.array([[np.nan], [np.nan], [1.], [2.], [3.], [4.], [np.nan]], dtype=np.float32)
        item = dict(
            file="daily.txt", actual=np.zeros_like(predicted), median=predicted.copy(),
            crps=predicted.copy(), intervals={}, initialization_samples=2,
            scored_windows=2, scored_time_samples=4,
        )
        indices = np.arange(2, 6)
        metrics = _checked_file_metrics(evaluator, item, indices, ())
        self.assertEqual(metrics["masked_reconstruction_mse"], 7.5)
        item["crps"][4, 0] = np.nan
        with self.assertRaisesRegex(NonFiniteTensorError, "tensor=crps; node=F") as raised:
            _checked_file_metrics(evaluator, item, indices, ())
        self.assertIn("window=2 (zero-based)", raised.exception.__notes__[0])
        item["crps"] = predicted.copy()
        item["median"][4, 0] = 2e19
        with self.assertRaisesRegex(NonFiniteTensorError, "tensor=squared_prediction_error; node=F"):
            _checked_file_metrics(evaluator, item, indices, ())
        # All individual squares can be finite while their float32 sum overflows.
        item["median"][indices] = 1e19
        with np.errstate(over="ignore"):
            with self.assertRaisesRegex(AssertionError, "Non-finite reduction.*file=daily.txt.*node=F"):
                _checked_file_metrics(evaluator, item, indices, ())

    def test_anomaly_counts_keep_sustained_windows_and_reset_at_gaps(self) -> None:
        window_flags = np.asarray(
            [
                [True, True],
                [True, True],
                [True, False],
                [True, True],
                [True, True],
                [True, True],
            ],
            dtype=bool,
        )
        counts = _anomaly_flag_counts_from_window_flags(
            window_flags=window_flags,
            target_names=("R", "D"),
            persistence_windows=(5,),
        )["5"]

        # R has six consecutive bad windows, so windows five and six both flag.
        # D's good third window resets only D, preventing a persistent flag.
        self.assertEqual(counts["by_target"], {"R": 2, "D": 0})
        self.assertEqual(counts["total_node_flags"], 2)
        self.assertEqual(counts["any_target_flagged_windows"], 2)

    def _run_clean_stride(self, stride_samples: int) -> dict:
        class CleanDataset(torch.utils.data.Dataset):
            def __init__(self, stride: int) -> None:
                self.stride = stride
                self.starts = (0, stride, 2 * stride)
                self.raw_x = np.arange(
                    4 + 2 * stride,
                    dtype=np.float32,
                ).reshape(-1, 1)
                self.elapsed_sec = np.arange(len(self.raw_x), dtype=np.float32)

            def __len__(self) -> int:
                return len(self.starts)

            def __getitem__(self, index: int) -> dict:
                start = self.starts[index]
                indices = torch.arange(start, start + 4)
                return {
                    "x": indices.to(torch.float32).reshape(1, 4),
                    "regime": torch.tensor(0),
                    "center_sec": torch.tensor(float(start + 2)),
                    "sample_indices": indices,
                }

        class CleanEvaluator:
            target_channel_indices = (0,)
            target_channel_names = ("sensor",)
            node_specs = (SimpleNamespace(name="Sensor", channel_indices=(0,)),)
            train_dataset = SimpleNamespace(window_samples=4)

            def __init__(self, stride: int) -> None:
                self.dataset = CleanDataset(stride)
                self.device = torch.device("cpu")

            def make_streaming_dataset(self, file_path, streaming_stride_samples):
                self.assert_stride = streaming_stride_samples
                return self.dataset

            def encode_observed_sequence(self, x, regime, initial_state=None):
                return torch.zeros(x.shape[0], 1, 1)

            def sample_encoded_transitions(
                self,
                x_current,
                current_z_observed,
                previous_z_observed,
                current_regime,
                num_samples,
                interval_levels,
                generator,
                current_center_sec,
            ):
                values = x_current[:, :1, :]
                intervals = []
                for _ in interval_levels:
                    intervals.append(torch.stack((values - 0.5, values + 0.5)))
                return {
                    "median": values,
                    "crps": torch.zeros_like(values),
                    "intervals": torch.stack(intervals),
                }

        evaluator = CleanEvaluator(stride_samples)
        result = _evaluate_streaming_file(
            evaluator=evaluator,
            file_path=Path("synthetic.txt"),
            num_samples=2,
            batch_size=8,
            streaming_stride_samples=stride_samples,
            interval_levels=(0.5, 0.9),
            generator=torch.Generator().manual_seed(2),
        )
        self.assertEqual(evaluator.assert_stride, stride_samples)
        return result

    def test_clean_overlap_scores_only_each_new_tail(self) -> None:
        result = self._run_clean_stride(stride_samples=2)
        self.assertTrue(np.isnan(result["median"][:4]).all())
        np.testing.assert_allclose(result["median"][4:, 0], [4.0, 5.0, 6.0, 7.0])
        self.assertEqual(result["scored_time_samples"], 4)

    def test_clean_nonoverlap_scores_the_full_current_windows(self) -> None:
        result = self._run_clean_stride(stride_samples=4)
        self.assertTrue(np.isnan(result["median"][:4]).all())
        np.testing.assert_allclose(result["median"][4:, 0], np.arange(4, 12))
        self.assertEqual(result["scored_time_samples"], 8)

    def test_window_persistence_keeps_flagging_after_threshold_is_reached(self) -> None:
        raw = np.ones((6, 1), dtype=bool)
        persistent, run_lengths, final_runs = consecutive_persistence(
            raw,
            required_steps=5,
        )

        np.testing.assert_array_equal(
            persistent[:, 0],
            [False, False, False, False, True, True],
        )
        np.testing.assert_array_equal(run_lengths[:, 0], [1, 2, 3, 4, 5, 6])
        np.testing.assert_array_equal(final_runs, [6])
        self.assertEqual(int(persistent.sum()), 2)

    def test_persistence_carries_between_streaming_window_batches(self) -> None:
        first_flags = np.ones((3, 1), dtype=bool)
        first_persistent, _, first_runs = consecutive_persistence(
            first_flags,
            required_steps=5,
        )
        second_persistent, second_runs, _ = consecutive_persistence(
            np.ones((3, 1), dtype=bool),
            required_steps=5,
            initial_run_lengths=first_runs,
        )

        self.assertFalse(first_persistent.any())
        np.testing.assert_array_equal(
            second_persistent[:, 0],
            [False, True, True],
        )
        np.testing.assert_array_equal(second_runs[:, 0], [4, 5, 6])

    def test_normalized_crps_is_scale_invariant_and_finite(self) -> None:
        samples = torch.tensor(
            [
                [[[1.0, 2.0]]],
                [[[2.0, 3.0]]],
                [[[3.0, 4.0]]],
            ]
        )
        observed = torch.tensor([[[2.5, 2.5]]])
        _, normalized = scale_normalized_crps(
            samples,
            observed,
            scale_floor=1e-6,
        )
        _, scaled = scale_normalized_crps(
            samples * 100.0,
            observed * 100.0,
            scale_floor=1e-4,
        )
        torch.testing.assert_close(normalized, scaled)

        _, collapsed = scale_normalized_crps(
            torch.zeros(3, 1, 1, 2),
            torch.ones(1, 1, 2),
            scale_floor=1e-6,
        )
        self.assertTrue(torch.isfinite(collapsed).all())

    def test_gate_statistic_is_new_tail_median(self) -> None:
        scores = torch.tensor(
            [[[999.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 100.0]]]
        )
        torch.testing.assert_close(
            new_tail_crps(scores, tail_samples=8),
            torch.tensor([[[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 100.0]]]),
        )
        torch.testing.assert_close(
            new_tail_median_score(scores, tail_samples=8),
            torch.tensor([[4.5]]),
        )

        isolated_outlier = torch.tensor(
            [[[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 100.0]]]
        )
        broad_mismatch = torch.tensor(
            [[[1.0, 1.0, 1.0, 1.0, 10.0, 10.0, 10.0, 10.0]]]
        )
        torch.testing.assert_close(
            new_tail_median_score(isolated_outlier, tail_samples=8),
            torch.tensor([[1.0]]),
        )
        torch.testing.assert_close(
            new_tail_median_score(broad_mismatch, tail_samples=8),
            torch.tensor([[5.5]]),
        )

    def test_selects_and_routes_parent_state(self) -> None:
        _, accepted = run_gate({"b": 1.0, "c": 1.0})
        torch.testing.assert_close(
            accepted["selected_z"][0, :, 0],
            torch.tensor([10.0, 20.0, 70.0, 170.0]),
        )
        self.assertEqual(
            accepted["gated_node_flags"],
            {"B": False, "C": False},
        )

        evaluator, rejected = run_gate({"b": 0.0, "c": 1.0})
        torch.testing.assert_close(
            rejected["selected_z"][0, :, 0],
            torch.tensor([10.0, -2.0, 48.0, 148.0]),
        )
        self.assertEqual(
            rejected["gated_node_flags"],
            {"B": True, "C": False},
        )
        # The deterministic node was recomputed from repaired B, then both C
        # candidates received that recomputed state.
        self.assertEqual(
            evaluator.affine_scm_flow.contexts["L"][0, 1, 0].item(), -2.0
        )
        self.assertEqual(
            evaluator.affine_scm_flow.contexts["C"][0, 2, 0].item(), 48.0
        )
        self.assertEqual(
            evaluator.temporal_prior.contexts["C"][0, 2, 0].item(), 48.0
        )

    def test_gate_only_path_matches_full_path_and_rng_state(self) -> None:
        arguments = {
            "x_current": torch.zeros(1, 3, 2),
            "previous_z_selected": torch.zeros(1, 4, 1),
            "current_regime": None,
            "current_center_sec": None,
            "window_gate_thresholds": {"b": 0.0, "c": 1.0},
            "tail_samples": 1,
            "num_samples": 4,
            "interval_levels": (0.5, 0.9),
        }
        full_generator = torch.Generator().manual_seed(11)
        gate_generator = torch.Generator().manual_seed(11)

        full = make_evaluator().gated_encoded_transition(
            **arguments,
            generator=full_generator,
        )
        gate_only = make_evaluator().gated_encoded_transition(
            **arguments,
            generator=gate_generator,
            return_diagnostics=False,
        )

        self.assertEqual(
            set(gate_only),
            {"selected_z", "gated_node_flags"},
        )
        self.assertTrue(torch.equal(full["selected_z"], gate_only["selected_z"]))
        self.assertEqual(full["gated_node_flags"], gate_only["gated_node_flags"])
        self.assertTrue(
            torch.equal(full_generator.get_state(), gate_generator.get_state())
        )

    def test_whole_file_rollout_carries_immediate_selected_state(self) -> None:
        class RollingDataset:
            streaming_stride_samples = 2
            raw_x = np.arange(8, dtype=np.float32).reshape(8, 1)
            elapsed_sec = np.arange(8, dtype=np.float32)

            def __len__(self) -> int:
                return 3

        class RolloutEvaluator:
            target_channel_indices = (0,)
            target_channel_names = ("sensor",)
            target_node_names = ("Sensor",)
            node_specs = (
                SimpleNamespace(name="Sensor", channels=("sensor",), channel_indices=(0,)),
            )
            train_dataset = SimpleNamespace(window_samples=4)

            def __init__(self) -> None:
                self.dataset = RollingDataset()
                self.previous_states: list[float] = []
                self.window_gate_thresholds: list[dict[str, float]] = []

            def make_streaming_dataset(self, file_path, streaming_stride_samples):
                self.assert_stride = streaming_stride_samples
                return self.dataset

            def initialize_streaming_step(self, dataset):
                return {"selected_z": torch.tensor([[[10.0]]])}

            def predict_streaming_step(
                self,
                dataset,
                step_index,
                previous_z_selected,
                window_gate_thresholds,
                num_samples,
                interval_levels,
                generator,
            ):
                self.previous_states.append(float(previous_z_selected.item()))
                self.window_gate_thresholds.append(dict(window_gate_thresholds))
                start = 2 * step_index
                indices = list(range(start, start + 4))
                value = float(step_index)
                window = [[value] for _ in range(4)]
                bounds = {
                    str(int(round(level * 100))): {
                        "lower": [[value - 0.5] for _ in range(4)],
                        "upper": [[value + 0.5] for _ in range(4)],
                    }
                    for level in interval_levels
                }
                return {
                    # Step one simulates an immediate p_lambda repair. Step two
                    # must receive this value without waiting for persistence.
                    "selected_z": torch.tensor(
                        [[[-2.0 if step_index == 1 else 30.0]]]
                    ),
                    "sample_indices": indices,
                    "median": window,
                    "crps": [[0.1 * step_index] for _ in range(4)],
                    "intervals": bounds,
                    "gated_node_flags": {"Sensor": True},
                    "new_tail_start_offset": 2,
                }

            def encode_observed_sequence(self, *args, **kwargs):
                raise AssertionError("Gated rollout must not teacher-force state")

            def sample_encoded_transitions(self, *args, **kwargs):
                raise AssertionError("Gated rollout must not use batch predictor")

        evaluator = RolloutEvaluator()
        result = _evaluate_gated_rollout_file(
            evaluator=evaluator,
            file_path=Path("synthetic.txt"),
            window_gate_thresholds={"sensor": 1.5},
            num_samples=2,
            streaming_stride_samples=2,
            persistence_windows=(2, 5),
            interval_levels=(0.5, 0.9),
            generator=torch.Generator().manual_seed(4),
        )

        self.assertEqual(evaluator.previous_states, [10.0, -2.0])
        self.assertEqual(
            evaluator.window_gate_thresholds,
            [{"sensor": 1.5}] * 2,
        )
        self.assertEqual(evaluator.assert_stride, 2)
        self.assertTrue(np.isnan(result["median"][:4]).all())
        np.testing.assert_allclose(result["median"][4:, 0], [1.0, 1.0, 2.0, 2.0])
        self.assertTrue(np.isnan(result["crps"][:4]).all())
        np.testing.assert_allclose(result["crps"][4:, 0], [0.1, 0.1, 0.2, 0.2])
        for label in (50, 90):
            self.assertTrue(np.isnan(result["intervals"][label]["lower"][:4]).all())
            np.testing.assert_allclose(
                result["intervals"][label]["lower"][4:, 0],
                [0.5, 0.5, 1.5, 1.5],
            )
            np.testing.assert_allclose(
                result["intervals"][label]["upper"][4:, 0],
                [1.5, 1.5, 2.5, 2.5],
            )
        self.assertEqual(result["scored_time_samples"], 4)
        self.assertEqual(result["trailing_unscored_samples"], 0)
        self.assertNotIn("gated_node_flags", result)
        self.assertNotIn("persistence", result)
        self.assertEqual(
            result["anomaly_flag_counts"]["2"]["total_node_flags"],
            1,
        )


if __name__ == "__main__":
    unittest.main()
