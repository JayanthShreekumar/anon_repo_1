"""Live settings must preserve model state and keep persistence consistent."""

import threading
import unittest
from unittest.mock import MagicMock, Mock

import torch

from frontend.app import FrontendServer, SimulationSession
from frontend.anomalies import InjectionSettings


class FrontendSettingsTest(unittest.TestCase):
    def setUp(self):
        # Exercise session methods without opening a listening socket.
        self.server = FrontendServer.__new__(FrontendServer)
        self.server.model_lock = threading.Lock()
        self.server.session_lock = threading.Lock()
        self.server.evaluator = Mock()
        self.server.evaluator.target_channel_names = ("rpm", "fuel")
        self.server.target_node_by_channel = ("N", "F")
        self.server.num_samples = 100
        self.server.interval_levels = (0.9,)
        self.server.regime_std = None
        self.server.calibrations = {
            "95": {"percentile": 95.0, "window_gate_thresholds": {"rpm": 5.0, "fuel": 6.0}},
            "99": {"percentile": 99.0, "window_gate_thresholds": {"rpm": 10.0, "fuel": 12.0}},
        }
        dataset = MagicMock()
        dataset.__len__.return_value = 10
        dataset.settings = InjectionSettings("N")
        dataset.injected = [False, False]
        dataset.attempted = [False, False]
        dataset.clean_observed.return_value = [[1, 2], [1, 2]]
        dataset.configure.side_effect = lambda settings, scales: setattr(dataset, "settings", settings)
        self.session = SimulationSession(
            session_id="test", file_name="flight.txt", dataset=dataset,
            generator=torch.Generator().manual_seed(7), next_step=5,
            previous_z_selected=torch.tensor([1.0]), alpha_percentile=95.0,
            window_gate_thresholds={"rpm": 5.0, "fuel": 6.0},
            persistence_required_windows=5, persistence_run_lengths=[4, 0],
            injection_run_lengths=[3, 0],
            last_sample_index=9, current_score_available=True,
        )
        self.server.sessions = {"test": self.session}

    def step(self):
        self.server.evaluator.predict_streaming_step.return_value = {
            "selected_z": torch.tensor([2.0]),
            "step_index": self.session.next_step,
            "sample_indices": [10, 11],
            "crps": [[1.0, 1.0], [1.0, 1.0]],
            "new_tail_start_offset": 0,
            "gated_node_flags": {"N": True, "F": False},
        }
        return self.server.step_simulation("test")

    def test_rho_rechecks_current_alert_without_advancing_state(self):
        state = self.session.previous_z_selected
        rng = self.session.generator.get_state().clone()
        response = self.server.update_settings("test", persistence_windows=2)
        self.assertEqual(response["current_window_persistent_anomaly"], [True, False])
        self.assertEqual(response["current_window_eligible_anomaly"], [True, False])
        self.assertFalse(response["alpha_changed"])
        self.assertTrue(response["rho_changed"])
        self.assertEqual(response["change_sample"], 9.5)
        self.assertEqual(self.session.persistence_run_lengths, [4, 0])
        self.assertIs(self.session.previous_z_selected, state)
        self.assertTrue(torch.equal(self.session.generator.get_state(), rng))
        self.assertEqual(self.session.next_step, 5)
        self.server.evaluator.predict_streaming_step.assert_not_called()
        raised = self.server.update_settings("test", persistence_windows=10)
        self.assertEqual(raised["current_window_persistent_anomaly"], [False, False])
        step = self.step()
        self.assertEqual(step["window_persistence_run_length"], [5, 0])
        self.assertEqual(step["window_persistent_anomaly"], [False, False])

    def test_alpha_resets_counts_and_applies_to_next_window(self):
        state = self.session.previous_z_selected
        rng = self.session.generator.get_state().clone()
        response = self.server.update_settings("test", 99, 2)
        self.assertTrue(response["alpha_changed"])
        self.assertIsNone(response["current_window_persistent_anomaly"])
        self.assertEqual(self.session.persistence_run_lengths, [0, 0])
        self.assertEqual(self.session.injection_run_lengths, [3, 0])
        self.assertIs(self.session.previous_z_selected, state)
        self.assertTrue(torch.equal(self.session.generator.get_state(), rng))
        self.server.evaluator.predict_streaming_step.assert_not_called()
        # Changing rho before another step must not repaint an old-alpha alert.
        follow_up = self.server.update_settings("test", persistence_windows=1)
        self.assertIsNone(follow_up["current_window_persistent_anomaly"])
        step = self.step()
        self.assertEqual(step["alpha_percentile"], 99)
        self.assertEqual(step["window_persistence_run_length"], [1, 0])
        self.assertEqual(step["window_persistent_anomaly"], [True, False])
        kwargs = self.server.evaluator.predict_streaming_step.call_args.kwargs
        self.assertIs(kwargs["previous_z_selected"], state)
        self.assertEqual(kwargs["window_gate_thresholds"], {"rpm": 10.0, "fuel": 12.0})
        # A later update cannot change a previously returned window's settings.
        self.server.update_settings("test", 95, 5)
        self.assertEqual(step["window_gate_thresholds"]["rpm"], 10)
        self.assertEqual(step["persistence_required_windows"], 1)

    def test_unchanged_settings_preserve_streak(self):
        response = self.server.update_settings("test", 95, 5)
        self.assertFalse(response["alpha_changed"])
        self.assertFalse(response["rho_changed"])
        self.assertEqual(self.session.persistence_run_lengths, [4, 0])

    def test_invalid_settings_leave_session_unchanged(self):
        for percentile, rho in [(98, 2), (99, 1.5), (99, 0), (99, float("nan"))]:
            with self.subTest(percentile=percentile, rho=rho):
                with self.assertRaises(ValueError):
                    self.server.update_settings("test", percentile, rho)
                self.assertEqual(self.session.alpha_percentile, 95)
                self.assertEqual(self.session.persistence_required_windows, 5)
                self.assertEqual(self.session.persistence_run_lengths, [4, 0])

    def test_settings_before_initialization_have_no_alert(self):
        self.session.next_step = 0
        self.session.last_sample_index = -1
        self.session.current_score_available = False
        response = self.server.update_settings("test", 99, 1)
        self.assertEqual(response["change_sample"], -0.5)
        self.assertIsNone(response["current_window_persistent_anomaly"])

    def test_step_counts_only_effective_injections_and_resets_on_clean_window(self):
        self.session.dataset.injected = [True, False]
        self.session.injection_run_lengths = [0, 0]
        self.server.update_settings("test", persistence_windows=2)
        first = self.step()
        self.assertEqual(first["window_injected"], [True, False])
        self.assertEqual(first["window_eligible_anomaly"], [False, False])
        second = self.step()
        self.assertEqual(second["window_eligible_anomaly"], [True, False])
        self.assertEqual(second["window_injection_run_length"], [2, 0])
        self.session.dataset.injected = [False, False]
        third = self.step()
        self.assertEqual(third["window_eligible_anomaly"], [False, False])
        self.assertEqual(third["window_injection_run_length"], [0, 0])

    def test_invalid_injection_does_not_apply_other_settings(self):
        for payload in [{"node": "unknown"}, {"probability": 1.5}, {"duration": 0}]:
            with self.assertRaises(ValueError):
                self.server.update_settings("test", 99, 2, injection=payload)
            self.assertEqual(self.session.alpha_percentile, 95)
            self.assertEqual(self.session.persistence_required_windows, 5)
            self.session.dataset.configure.assert_not_called()


if __name__ == "__main__":
    unittest.main()
