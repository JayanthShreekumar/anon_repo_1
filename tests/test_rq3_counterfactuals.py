import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from models.affine_scm_flow import AffineSCMFlow
from models.node_window_encoder import load_node_specs
from RQ3.counterfactual_core import (
    assert_counterfactual_invariants,
    descendants_of,
    rollout_final_intervention,
    sample_posterior,
)
from RQ3.evaluate_counterfactuals import (
    EFFECT_COLOR,
    GROUND_TRUTH_COLOR,
    INTERVENTION_COLOR,
    PAPER_LINE_WIDTH,
    REFERENCE_COLOR,
    effect_crps_metrics,
    observed_difference_in_differences,
    paper_result_figure,
    selected_pairs,
    stable_pair_seed,
)
from matplotlib import pyplot as plt


GRAPH_TOML = """
[graph]
nodes = ["A", "U", "L", "B"]
edges = [["A", "L"], ["L", "B"]]

[state_space]
temporal_self_edges = true

[model]
latent_dim = 2

[nodes.A]
kind = "observed"
channels = ["a"]

[nodes.U]
kind = "observed"
channels = ["u"]

[nodes.L]
kind = "latent_deterministic"
channels = []

[nodes.B]
kind = "observed"
channels = ["b"]
"""


class RQ3CounterfactualTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        graph_path = self.root / "graph.toml"
        graph_path.write_text(GRAPH_TOML, encoding="utf-8")
        specs = load_node_specs(graph_path, ["a", "u", "b"])
        torch.manual_seed(9)
        self.flow = AffineSCMFlow(
            graph_path, specs, latent_dim=2, hidden_dim=8
        )

    def test_final_rollout_matches_baseline_when_action_is_unchanged(self) -> None:
        epsilon = torch.randn(5, 3, 3, 2)
        baseline = self.flow.forward_from_epsilon(epsilon)["z"]
        action = baseline[:, -1, self.flow.node_index["A"]]
        result = rollout_final_intervention(
            self.flow,
            epsilon=epsilon,
            baseline_z=baseline,
            intervention_node="A",
            intervention_z=action,
            final_regime=None,
        )
        torch.testing.assert_close(result, baseline)

    def test_action_changes_only_action_and_descendants(self) -> None:
        epsilon = torch.randn(4, 3, 3, 2)
        baseline = self.flow.forward_from_epsilon(epsilon)["z"]
        action = baseline[:, -1, self.flow.node_index["A"]] + 2.0
        result = rollout_final_intervention(
            self.flow,
            epsilon=epsilon,
            baseline_z=baseline,
            intervention_node="A",
            intervention_z=action,
            final_regime=None,
        )
        assert_counterfactual_invariants(
            self.flow,
            baseline_z=baseline,
            counterfactual_z=result,
            intervention_node="A",
            intervention_z=action,
        )
        self.assertEqual(descendants_of(self.flow, "A"), {"L", "B"})
        self.assertFalse(torch.allclose(
            result[:, -1, self.flow.node_index["B"]],
            baseline[:, -1, self.flow.node_index["B"]],
        ))

    def test_posterior_sampling_is_reproducible(self) -> None:
        mean = torch.zeros(1, 3, 2, 2)
        logvar = torch.zeros_like(mean)
        first, _ = sample_posterior(
            mean, logvar, 7, torch.Generator().manual_seed(11)
        )
        second, _ = sample_posterior(
            mean, logvar, 7, torch.Generator().manual_seed(11)
        )
        torch.testing.assert_close(first, second)
        self.assertEqual(first.shape, (7, 3, 2, 2))
        self.assertEqual(stable_pair_seed(7, "pair-a"), stable_pair_seed(7, "pair-a"))
        self.assertNotEqual(stable_pair_seed(7, "pair-a"), stable_pair_seed(7, "pair-b"))

    def test_observed_contrast_is_difference_in_differences(self) -> None:
        control = np.asarray([[1.0, 1.0], [2.0, 4.0]])
        factual = np.asarray([[10.0, 10.0], [13.0, 15.0]])
        np.testing.assert_allclose(
            observed_difference_in_differences(factual, control),
            np.asarray([2.0, 2.0]),
        )

    def test_effect_and_zero_effect_crps(self) -> None:
        predicted_samples = np.asarray(
            [[0.0, 2.0], [2.0, 4.0]], dtype=np.float32
        )
        observed = np.asarray([1.0, 3.0], dtype=np.float32)
        effect_crps, zero_effect_crps = effect_crps_metrics(
            predicted_samples, observed
        )
        self.assertAlmostEqual(effect_crps, 0.5)
        self.assertAlmostEqual(zero_effect_crps, 2.0)

    def test_manual_review_selection(self) -> None:
        path = self.root / "pairs.csv"
        pd.DataFrame(
            {
                "event_id": ["a", "b", "c"],
                "factual_run_id": ["f", "f", "f"],
                "factual_final_start": [8, 9, 10],
                "control_run_id": ["c", "c", "c"],
                "control_final_start": [8, 9, 10],
                "manual_keep": ["keep", "reject", ""],
            }
        ).to_csv(path, index=False)
        selected = selected_pairs(path, require_reviewed=True)
        self.assertEqual(selected["event_id"].tolist(), ["a"])

    def test_paper_figure_has_six_semantic_lines_and_no_legend(self) -> None:
        result = {
            "factual_intervention": np.ones((3, 1, 4)),
            "factual_outcome": np.ones((3, 1, 4)) * 2.0,
            "transition_intervention": np.ones((3, 1, 4)) * 2.5,
            "transition_outcome": np.ones((3, 1, 4)) * 3.5,
            "requested_action": np.ones((1, 4)) * 2.5,
            "decoded_action_samples": np.ones((5, 1, 4)) * 3.0,
            "counterfactual_outcome_samples": np.ones((5, 1, 4)) * 4.0,
        }
        figure = paper_result_figure(
            result, sample_rate_hz=0.5, stride_samples=4
        )
        self.addCleanup(plt.close, figure)
        self.assertEqual(len(figure.axes), 2)
        lines = [line for axis in figure.axes for line in axis.lines]
        self.assertEqual(len(lines), 6)
        self.assertEqual(
            [line.get_color() for line in lines],
            [
                GROUND_TRUTH_COLOR,
                REFERENCE_COLOR,
                INTERVENTION_COLOR,
                GROUND_TRUTH_COLOR,
                REFERENCE_COLOR,
                EFFECT_COLOR,
            ],
        )
        self.assertTrue(
            all(line.get_linewidth() == PAPER_LINE_WIDTH for line in lines)
        )
        self.assertEqual(
            [line.get_linestyle() for line in lines],
            ["-", "-", "-", "-", "-", "-"],
        )
        self.assertTrue(all(axis.get_legend() is None for axis in figure.axes))
        self.assertEqual(len(lines[0].get_xdata()), 12)
        self.assertEqual(len(lines[1].get_xdata()), 12)
        self.assertEqual(len(lines[2].get_xdata()), 5)
        self.assertEqual(float(lines[2].get_xdata()[0]), 14.0)
        self.assertEqual(float(lines[2].get_ydata()[0]), 1.0)
        np.testing.assert_allclose(lines[2].get_ydata()[1:], 2.5)
        np.testing.assert_allclose(lines[2].get_ydata()[1:], lines[1].get_ydata()[-4:])
        self.assertEqual([axis.get_ylabel() for axis in figure.axes], ["$C$", "$Y$"])
        self.assertEqual(figure.axes[1].get_xlabel(), "")


if __name__ == "__main__":
    unittest.main()
