import tempfile
import unittest
from pathlib import Path

import torch

from models.affine_scm_flow import AffineSCMFlow
from models.node_window_encoder import load_node_specs


GRAPH_TOML = """
[graph]
nodes = ["A", "L", "B"]
edges = [["A", "L"], ["L", "B"]]

[state_space]
temporal_self_edges = {temporal_self_edges}

[model]
latent_dim = 2

[nodes.A]
kind = "observed"
channels = ["a"]

[nodes.L]
kind = "latent_deterministic"
channels = []

[nodes.B]
kind = "observed"
channels = ["b"]
"""


class DeterministicLatentFlowTest(unittest.TestCase):
    def _make_flow(self, temporal_self_edges: bool = True) -> AffineSCMFlow:
        self.temp_dir = tempfile.TemporaryDirectory()
        graph_path = Path(self.temp_dir.name) / "graph.toml"
        graph_path.write_text(
            GRAPH_TOML.format(
                temporal_self_edges=str(temporal_self_edges).lower()
            ),
            encoding="utf-8",
        )
        specs = load_node_specs(graph_path, ["a", "b"])
        return AffineSCMFlow(graph_path, specs, latent_dim=2, hidden_dim=8)

    def tearDown(self) -> None:
        if hasattr(self, "temp_dir"):
            self.temp_dir.cleanup()

    def test_observed_noise_generates_all_nodes_and_inverts(self) -> None:
        torch.manual_seed(3)
        flow = self._make_flow()
        epsilon = torch.randn(2, 3, 2, 2, requires_grad=True)

        result = flow.forward_from_epsilon(epsilon)
        self.assertEqual(result["z"].shape, (2, 3, 3, 2))
        self.assertEqual(result["loc"].shape, epsilon.shape)
        self.assertEqual(result["scale"].shape, epsilon.shape)
        self.assertEqual(result["log_abs_det"].shape, (2, 3, 2))
        self.assertEqual(flow.observed_node_names, ["A", "B"])
        self.assertEqual(flow.deterministic_node_names, ["L"])

        inverse = flow.inverse(result["z"])
        torch.testing.assert_close(inverse["epsilon"], epsilon)

        # The latent has no direct objective; it learns through its observed
        # descendant's state.
        result["z"][:, :, flow.node_index["B"]].sum().backward()
        gradient = flow.initial_deterministic_mechanisms["L"].net[0].weight.grad
        self.assertIsNotNone(gradient)
        self.assertGreater(float(gradient.abs().sum()), 0.0)

    def test_online_helpers_match_full_transition(self) -> None:
        torch.manual_seed(4)
        flow = self._make_flow()
        epsilon = torch.randn(2, 2, 2, 2)
        full_z = flow.forward_from_epsilon(epsilon)["z"]
        selected = torch.zeros_like(full_z[:, 1])

        selected[:, flow.node_index["A"]] = flow.transition_node(
            "A",
            epsilon[:, 1, flow.observed_node_index["A"]],
            selected,
            full_z[:, 0, flow.node_index["A"]],
        )["z"]
        selected[:, flow.node_index["L"]] = flow.transition_deterministic_node(
            "L",
            selected,
            full_z[:, 0, flow.node_index["L"]],
        )["z"]
        selected[:, flow.node_index["B"]] = flow.transition_node(
            "B",
            epsilon[:, 1, flow.observed_node_index["B"]],
            selected,
            full_z[:, 0, flow.node_index["B"]],
        )["z"]

        torch.testing.assert_close(selected, full_z[:, 1])

    def test_inverse_honors_initial_state(self) -> None:
        torch.manual_seed(6)
        flow = self._make_flow()
        epsilon = torch.randn(2, 2, 2, 2)
        initial_state = torch.randn(2, 3, 2)
        z = flow.forward_from_epsilon(
            epsilon,
            initial_state=initial_state,
        )["z"]

        recovered = flow.inverse(z, initial_state=initial_state)["epsilon"]
        torch.testing.assert_close(recovered, epsilon)

    def test_disabling_temporal_edges_reuses_initial_mechanisms(self) -> None:
        torch.manual_seed(5)
        flow = self._make_flow(temporal_self_edges=False)
        one_window = torch.randn(2, 1, 2, 2)
        epsilon = one_window.expand(-1, 3, -1, -1).clone()
        initial_state = torch.randn(2, 3, 2)

        z = flow.forward_from_epsilon(
            epsilon,
            initial_state=initial_state,
        )["z"]
        self.assertEqual(len(flow.transition_mechanisms), 0)
        self.assertEqual(len(flow.transition_deterministic_mechanisms), 0)
        torch.testing.assert_close(z[:, 0], z[:, 1])
        torch.testing.assert_close(z[:, 1], z[:, 2])


if __name__ == "__main__":
    unittest.main()
