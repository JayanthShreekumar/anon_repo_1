import tempfile
import unittest
from pathlib import Path

import torch

from losses import masked_first_difference_mse, masked_reconstruction_mse
from main import load_graph_config
from models import (
    AffineSCMFlow,
    GraphTemporalPrior,
    NodeWindowDecoder,
    load_node_specs,
)
from utils.wr_scm_flow_config import load_experiment_config


REPO_ROOT = Path(__file__).resolve().parents[1]
GRAPH_PATH = REPO_ROOT / "configs" / "wr_engine_graph.toml"


class TeacherForcedMaskedPredictionTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.graph = load_graph_config(GRAPH_PATH)
        specs = load_node_specs(GRAPH_PATH, self.graph.channel_order())
        self.prior = GraphTemporalPrior(
            graph_path=GRAPH_PATH,
            node_specs=specs,
            latent_dim=3,
            hidden_dim=8,
            num_hidden_layers=1,
        )
        self.z = torch.randn(2, 3, len(specs), 3)
        self.targets = self.graph.masked_reconstruction_nodes

    def test_config_masks_only_observed_nodes(self) -> None:
        self.assertTrue(self.targets)
        self.assertTrue(
            all(self.graph.nodes[name].is_observed for name in self.targets)
        )

    def test_config_loads_masked_first_difference_weight(self) -> None:
        config = load_experiment_config(GRAPH_PATH)
        self.assertEqual(config.masked_first_difference_weight, 0.0)

    def test_config_rejects_negative_masked_first_difference_weight(self) -> None:
        config = load_experiment_config(GRAPH_PATH)
        text = GRAPH_PATH.read_text(encoding="utf-8").replace(
            f"masked_first_difference_weight = {config.masked_first_difference_weight:g}",
            "masked_first_difference_weight = -0.1",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "graph.toml"
            path.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must be >= 0"):
                load_experiment_config(path)

    def test_prior_parameters_use_observed_axis(self) -> None:
        observed_count = sum(node.is_observed for node in self.graph.nodes.values())
        prior = self.prior(self.z)
        self.assertEqual(prior["mean"].shape, (2, 3, observed_count, 3))
        self.assertEqual(prior["logvar"].shape, (2, 3, observed_count, 3))

        with self.assertRaisesRegex(ValueError, "deterministic latent"):
            self.prior.masked_states(self.z, ["M"])

    def test_config_rejects_generated_masked_history(self) -> None:
        text = GRAPH_PATH.read_text(encoding="utf-8").replace(
            "use_observed_target_history = true",
            "use_observed_target_history = false",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "graph.toml"
            path.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fully teacher-forced"):
                load_experiment_config(path)

    def test_config_rejects_removed_streaming_stride(self) -> None:
        text = GRAPH_PATH.read_text(encoding="utf-8").replace(
            "[streaming_evaluation]\n",
            "[streaming_evaluation]\nstride_seconds = 2.0\n",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "graph.toml"
            path.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "was removed"):
                load_experiment_config(path)

    def test_config_rejects_stride_longer_than_context(self) -> None:
        config = load_experiment_config(GRAPH_PATH)
        invalid_stride = config.window_seconds + 1.0 / config.sample_rate_hz
        text = GRAPH_PATH.read_text(encoding="utf-8").replace(
            f"default_stride_seconds = {config.stride_seconds}",
            f"default_stride_seconds = {invalid_stride}",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "graph.toml"
            path.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "context-window duration"):
                load_experiment_config(path)

    def test_config_rejects_stride_off_the_sample_grid(self) -> None:
        config = load_experiment_config(GRAPH_PATH)
        invalid_stride = config.stride_seconds - 0.5 / config.sample_rate_hz
        text = GRAPH_PATH.read_text(encoding="utf-8").replace(
            f"default_stride_seconds = {config.stride_seconds}",
            f"default_stride_seconds = {invalid_stride}",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "graph.toml"
            path.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "whole sample"):
                load_experiment_config(path)

    def test_prior_reuses_parent_only_mechanism_without_self_edges(self) -> None:
        text = GRAPH_PATH.read_text(encoding="utf-8").replace(
            "temporal_self_edges = true",
            "temporal_self_edges = false",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "graph.toml"
            path.write_text(text, encoding="utf-8")
            graph = load_graph_config(path)
            specs = load_node_specs(path, graph.channel_order())
            prior = GraphTemporalPrior(
                graph_path=path,
                node_specs=specs,
                latent_dim=3,
                hidden_dim=8,
                num_hidden_layers=1,
            )
            output = prior(self.z)

        self.assertFalse(prior.temporal_self_edges)
        self.assertEqual(len(prior.transition_mechanisms), 0)
        root_index = prior.observed_node_index["C"]
        torch.testing.assert_close(
            output["mean"][:, 0, root_index],
            output["mean"][:, 1, root_index],
        )

    def test_multiple_masked_targets_equal_isolated_predictions(self) -> None:
        together = self.prior.masked_states(self.z, list(self.targets))

        for name in self.targets:
            graph_index = self.prior.node_index[name]
            observed_index = self.prior.observed_node_index[name]
            alone = self.prior.masked_states(self.z, [name])
            torch.testing.assert_close(
                together["z"][:, :, graph_index, :],
                alone["z"][:, :, graph_index, :],
            )
            torch.testing.assert_close(
                together["logvar"][:, :, observed_index, :],
                alone["logvar"][:, :, observed_index, :],
            )

    def test_multiple_sampled_targets_keep_factual_parent_context(self) -> None:
        together = self.prior.sample_masked_target_window(
            self.z,
            list(self.targets),
            num_samples=2,
        )

        for name in self.targets:
            observed_index = self.prior.observed_node_index[name]
            alone = self.prior.sample_masked_target_window(
                self.z,
                [name],
                num_samples=2,
            )
            torch.testing.assert_close(
                together["mean"][:, :, observed_index, :],
                alone["mean"][:, :, observed_index, :],
            )
            torch.testing.assert_close(
                together["logvar"][:, :, observed_index, :],
                alone["logvar"][:, :, observed_index, :],
            )

    def test_transition_node_matches_sequence_transition(self) -> None:
        name = self.targets[-1]
        graph_index = self.prior.node_index[name]
        observed_index = self.prior.observed_node_index[name]
        sequence = self.prior(self.z)
        one_node = self.prior.transition_node(
            node_name=name,
            current_states=self.z[:, -1],
            previous_state=self.z[:, -2, graph_index],
        )

        torch.testing.assert_close(
            one_node["mean"],
            sequence["mean"][:, -1, observed_index],
        )
        torch.testing.assert_close(
            one_node["logvar"],
            sequence["logvar"][:, -1, observed_index],
        )


class MaskedReconstructionLossTest(unittest.TestCase):
    def test_uses_standardized_selected_channels_only(self) -> None:
        x = torch.zeros(1, 2, 4, 1)
        prediction = x.clone()
        prediction[:, 0, 1:, :] = 1000.0  # Initial window is skipped.
        prediction[:, 1, 0, :] = 1000.0  # Unselected root is ignored.
        prediction[:, 1, 1, :] = 1.0
        prediction[:, 1, 2, :] = 3.0

        loss = masked_reconstruction_mse(
            x=x,
            x_masked_recon=prediction,
            channel_indices=(1, 2),
            skip_initial_window=True,
        )

        torch.testing.assert_close(loss, torch.tensor(5.0))

    def test_first_difference_uses_selected_channels_and_skips_initial(self) -> None:
        x = torch.zeros(1, 2, 4, 4)
        prediction = x.clone()
        prediction[:, 0, 1:, 1:] = 1000.0  # Initial window is skipped.
        prediction[:, 1, 0, :] = torch.tensor([0.0, 1000.0, 0.0, 1000.0])
        prediction[:, 1, 1, :] = torch.tensor([0.0, 1.0, 3.0, 6.0])
        prediction[:, 1, 2, :] = torch.tensor([0.0, -1.0, -1.0, 1.0])

        loss = masked_first_difference_mse(
            x=x,
            x_masked_recon=prediction,
            channel_indices=(1, 2),
            skip_initial_window=True,
        )

        torch.testing.assert_close(loss, torch.tensor(19.0 / 6.0))

    def test_first_difference_ignores_constant_level_offset(self) -> None:
        x = torch.randn(1, 2, 3, 4)
        prediction = x.clone()
        prediction[:, :, 1:, :] += 5.0

        loss = masked_first_difference_mse(
            x=x,
            x_masked_recon=prediction,
            channel_indices=(1, 2),
            skip_initial_window=False,
        )

        torch.testing.assert_close(loss, torch.tensor(0.0))


class NodewiseOnlineHelperTest(unittest.TestCase):
    def test_flow_and_decoder_helpers_match_the_full_paths(self) -> None:
        torch.manual_seed(5)
        graph = load_graph_config(GRAPH_PATH)
        specs = load_node_specs(GRAPH_PATH, graph.channel_order())
        latent_dim = 2
        flow = AffineSCMFlow(
            graph_path=GRAPH_PATH,
            node_specs=specs,
            latent_dim=latent_dim,
            hidden_dim=8,
        )
        decoder = NodeWindowDecoder(
            node_specs=specs,
            n_channels=len(graph.channel_order()),
            window_samples=4,
            latent_dim=latent_dim,
            hidden_dim=8,
        )

        observed_specs = [spec for spec in specs if spec.is_observed]
        epsilon = torch.randn(2, 2, len(observed_specs), latent_dim)
        full_z = flow.forward_from_epsilon(epsilon)["z"]
        selected = torch.zeros_like(full_z[:, 1])
        for graph_index, spec in enumerate(specs):
            if spec.is_observed:
                assert spec.observed_index is not None
                transition = flow.transition_node(
                    node_name=spec.name,
                    epsilon=epsilon[:, 1, spec.observed_index],
                    current_states=selected,
                    previous_state=full_z[:, 0, graph_index],
                )
            else:
                transition = flow.transition_deterministic_node(
                    node_name=spec.name,
                    current_states=selected,
                    previous_state=full_z[:, 0, graph_index],
                )
            selected[:, graph_index] = transition["z"]
        torch.testing.assert_close(selected, full_z[:, 1])

        decoded = decoder(full_z)
        for graph_index, spec in enumerate(specs):
            if not spec.is_observed:
                continue
            torch.testing.assert_close(
                decoder.decode_node(spec.name, full_z[:, :, graph_index]),
                decoded["by_node"][spec.name],
            )


if __name__ == "__main__":
    unittest.main()
