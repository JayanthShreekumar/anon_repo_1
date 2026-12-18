import unittest
from pathlib import Path

from main import apply_cli_overrides, load_graph_config, load_toml_config, parse_args
from utils.wr_scm_flow_config import load_experiment_config


REPO_ROOT = Path(__file__).resolve().parents[1]
GRAPH_PATH = REPO_ROOT / "configs" / "wr_engine_graph.toml"


class CLIOverrideTest(unittest.TestCase):
    def test_all_supported_overrides_reach_the_validated_config(self) -> None:
        args = parse_args(
            [
                "--graph",
                str(GRAPH_PATH),
                "--device",
                "cpu",
                "--run-name",
                "cli_override_test",
                "--default-sample-rate-hz",
                "1.0",
                "--default-context-seconds",
                "24",
                "--default-stride-seconds",
                "12",
                "--default-chunk-length",
                "12",
                "--default-regular-chunk-stride",
                "6",
                "--default-transition-chunk-stride",
                "2",
                "--latent-dim",
                "6",
                "--hidden-dim",
                "128",
                "--masked-target-z-kl-weight",
                "0.02",
                "--z-kl-weight",
                "0.03",
                "--epsilon-kl-weight",
                "0.04",
                "--free-bits-nats",
                "0.5",
            ]
        )
        original = load_toml_config(GRAPH_PATH)
        raw_config = load_toml_config(GRAPH_PATH)
        apply_cli_overrides(raw_config, args)

        config = load_experiment_config(GRAPH_PATH, raw_config=raw_config)
        graph = load_graph_config(GRAPH_PATH, raw_config=raw_config)

        self.assertEqual(config.sample_rate_hz, 1.0)
        self.assertEqual(config.device, "cpu")
        self.assertEqual(config.run_name, "cli_override_test")
        self.assertEqual(config.window_seconds, 24.0)
        self.assertEqual(config.stride_seconds, 12.0)
        self.assertEqual(config.chunk_length, 12)
        self.assertEqual(config.regular_chunk_stride, 6)
        self.assertEqual(config.transition_chunk_stride, 2)
        self.assertEqual(config.latent_dim, 6)
        self.assertEqual(config.hidden_dim, 128)
        self.assertEqual(config.masked_target_z_kl_weight, 0.02)
        self.assertEqual(config.z_kl_weight, 0.03)
        self.assertEqual(config.epsilon_kl_weight, 0.04)
        self.assertEqual(config.free_bits_nats, 0.5)
        self.assertEqual(graph.state_space.default_sample_rate_hz, 1.0)
        self.assertEqual(graph.state_space.default_context_seconds, 24.0)
        self.assertEqual(graph.latent_dim, 6)
        self.assertEqual(load_toml_config(GRAPH_PATH), original)

    def test_component_hidden_dim_is_rejected(self) -> None:
        raw_config = load_toml_config(GRAPH_PATH)
        raw_config["model"]["encoder"]["hidden_dim"] = 128

        with self.assertRaisesRegex(ValueError, "use model.hidden_dim"):
            load_experiment_config(GRAPH_PATH, raw_config=raw_config)

    def test_invalid_shared_hidden_dim_is_rejected(self) -> None:
        raw_config = load_toml_config(GRAPH_PATH)
        raw_config["model"]["hidden_dim"] = 0

        with self.assertRaisesRegex(ValueError, "model.hidden_dim"):
            load_experiment_config(GRAPH_PATH, raw_config=raw_config)

    def test_negative_free_bits_is_rejected(self) -> None:
        raw_config = load_toml_config(GRAPH_PATH)
        raw_config["loss"]["free_bits_nats"] = -1.0

        with self.assertRaisesRegex(ValueError, "free_bits_nats"):
            load_experiment_config(GRAPH_PATH, raw_config=raw_config)


if __name__ == "__main__":
    unittest.main()
