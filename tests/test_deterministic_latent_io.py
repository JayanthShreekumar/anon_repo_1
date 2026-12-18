import tempfile
import unittest
from pathlib import Path

import torch

from data.wr_state_space_dataset import load_graph_channels
from main import load_graph_config
from models.node_window_encoder import (
    NodeSpec,
    NodeWindowDecoder,
    NodeWindowEncoder,
    load_node_specs,
)


GRAPH_TOML = """
[graph]
nodes = ["A", "L", "B"]
edges = [["A", "L"], ["L", "B"]]
target_node = "B"
masked_reconstruction_nodes = ["B"]

[state_space]
temporal_self_edges = true

[model]
latent_dim = 2

[nodes.A]
channels = ["a"]

[nodes.L]
kind = "latent_deterministic"
channels = []

[nodes.B]
kind = "observed"
channels = ["b"]
"""


class DeterministicLatentIOTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.graph_path = Path(self.temp_dir.name) / "graph.toml"
        self.graph_path.write_text(GRAPH_TOML, encoding="utf-8")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_graph_and_node_specs_separate_graph_and_observed_axes(self) -> None:
        graph = load_graph_config(self.graph_path)
        self.assertEqual(graph.nodes["A"].kind, "observed")
        self.assertEqual(graph.nodes["L"].kind, "latent_deterministic")
        self.assertEqual(graph.channel_order(), ["a", "b"])
        self.assertEqual(load_graph_channels(self.graph_path), ["a", "b"])

        specs = load_node_specs(self.graph_path, ["a", "b"])
        self.assertEqual([spec.name for spec in specs], ["A", "L", "B"])
        self.assertEqual([spec.graph_index for spec in specs], [0, 1, 2])
        self.assertEqual([spec.observed_index for spec in specs], [0, None, 1])
        self.assertEqual([spec.is_observed for spec in specs], [True, False, True])

    def test_encoder_skips_latent_and_decoder_skips_its_output(self) -> None:
        specs = load_node_specs(self.graph_path, ["a", "b"])
        encoder = NodeWindowEncoder(
            node_specs=specs,
            window_samples=4,
            latent_dim=2,
            hidden_dim=8,
        )
        posterior = encoder(torch.randn(2, 3, 2, 4))
        self.assertEqual(posterior["mu_epsilon"].shape, (2, 3, 2, 2))
        self.assertEqual(posterior["logvar_epsilon"].shape, (2, 3, 2, 2))

        decoder = NodeWindowDecoder(
            node_specs=specs,
            n_channels=2,
            window_samples=4,
            latent_dim=2,
            hidden_dim=8,
        )
        decoded = decoder(torch.randn(2, 3, 3, 2))
        self.assertEqual(decoded["x_recon"].shape, (2, 3, 2, 4))
        self.assertEqual(set(decoded["by_node"]), {"A", "B"})
        with self.assertRaisesRegex(ValueError, "no decoder output"):
            decoder.decode_node("L", torch.randn(2, 3, 2))

    def test_node_spec_defaults_remain_observed(self) -> None:
        spec = NodeSpec("A", ("a",), (0,))
        self.assertTrue(spec.is_observed)
        self.assertIsNone(spec.graph_index)
        self.assertIsNone(spec.observed_index)

    def test_rejects_deterministic_root(self) -> None:
        text = GRAPH_TOML.replace(
            'edges = [["A", "L"], ["L", "B"]]',
            'edges = [["A", "B"], ["L", "B"]]',
        )
        self.graph_path.write_text(text, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "must have at least one parent"):
            load_graph_config(self.graph_path)

    def test_rejects_deterministic_measurement_target(self) -> None:
        text = GRAPH_TOML.replace('target_node = "B"', 'target_node = "L"')
        self.graph_path.write_text(text, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "target_node must be an observed"):
            load_graph_config(self.graph_path)

        text = GRAPH_TOML.replace(
            'masked_reconstruction_nodes = ["B"]',
            'masked_reconstruction_nodes = ["L"]',
        )
        self.graph_path.write_text(text, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "only observed nodes"):
            load_graph_config(self.graph_path)


if __name__ == "__main__":
    unittest.main()
