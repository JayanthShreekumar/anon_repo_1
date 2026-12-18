import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import numpy as np

from RQ3.prepare_pairs import load_saved_setup
from RQ3.run_all_models import geometry_key
from RQ5.train import DamadicsExperiment
from exp import WRSCMFlowExperiment
from main import apply_cli_overrides, load_graph_config, load_toml_config, parse_args
from utils.checkpointing import load_checkpoint_config, save_checkpoint
from utils.masked_reconstruction_eval import MaskedReconstructionEvaluator
from utils.wr_scm_flow_config import load_experiment_config, save_run_config


GRAPH_PATH = Path(__file__).resolve().parents[1] / "configs" / "wr_engine_graph.toml"


class RunConfigTest(unittest.TestCase):
    def test_both_trainers_save_current_weights_before_validation(self):
        for trainer in (WRSCMFlowExperiment, DamadicsExperiment):
            with self.subTest(trainer=trainer.__name__), tempfile.TemporaryDirectory() as directory:
                raw = load_toml_config(GRAPH_PATH)
                raw["training"].update(device="cpu", eval_every=1)
                raw["wandb"]["enabled"] = False
                raw["experiment"]["output_dir"] = directory
                path = Path(directory) / "graph.toml"
                config = save_run_config(load_experiment_config(GRAPH_PATH, raw_config=raw), raw, path)
                experiment = trainer(config, raw)
                experiment.run_dir.mkdir()
                experiment.loaders = {"train": object(), "val": object()}
                modules = []
                for name in ("encoder", "affine_scm_flow", "temporal_prior", "decoder"):
                    module = torch.nn.Linear(1, 1)
                    setattr(experiment, name, module)
                    modules.append(module)
                experiment.optimizer = torch.optim.AdamW([p for m in modules for p in m.parameters()])
                experiment.normalization = {"mean": [0.], "std": [1.]}
                experiment.split_files = {"train": ["train.txt"], "val": ["val.txt"]}

                def run_epoch(split, epoch, train, phase):
                    if split == "train":
                        with torch.no_grad():
                            experiment.encoder.weight.fill_(42.)
                        return {"loss": 1.}
                    raise AssertionError("injected validation failure")

                with patch.object(experiment, "setup"), patch.object(experiment, "run_epoch", side_effect=run_epoch):
                    with self.assertRaisesRegex(AssertionError, "injected validation failure"):
                        experiment.fit()
                checkpoint = torch.load(experiment.run_dir / "checkpoint_last.pt", weights_only=True)
                self.assertEqual(checkpoint["epoch"], 1)
                self.assertEqual(checkpoint["encoder"]["weight"].item(), 42.)

    def test_setup_and_checkpoint_preserve_overrides_after_source_is_changed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.toml"
            source.write_text(GRAPH_PATH.read_text())
            raw = load_toml_config(source)
            raw["experiment"]["output_dir"] = str(root / "runs")
            raw["data"]["data_dir"] = str(root / "data")
            validation_dir = root / "data" / "val"
            validation_dir.mkdir(parents=True)
            (validation_dir / "log.txt").touch()
            args = parse_args([
                "--graph", str(source), "--device", "cpu", "--run-name", "hz0125",
                "--default-sample-rate-hz", "0.125",
                "--default-context-seconds", "64", "--default-stride-seconds", "32",
                "--latent-dim", "4", "--hidden-dim", "8", "--free-bits-nats", "0",
            ])
            apply_cli_overrides(raw, args)
            config = load_experiment_config(source, raw_config=raw)
            channels = load_graph_config(source, raw_config=raw).channel_order()
            dataset = SimpleNamespace(
                channels=channels, window_samples=8, stride_samples=4,
                regime_to_id={"cruise": 0},
                mean=np.zeros(len(channels), dtype=np.float32),
                std=np.ones(len(channels), dtype=np.float32),
            )
            experiment = WRSCMFlowExperiment(config, raw)
            with (
                patch("utils.wr_scm_flow_setup.make_wr_dataloaders", return_value={
                    "train": SimpleNamespace(dataset=dataset),
                }) as make_loaders,
                patch("utils.wr_scm_flow_setup.init_wandb", return_value=None),
                patch("utils.wr_scm_flow_setup.log_wandb_parameter_counts"),
                patch("utils.wr_scm_flow_setup.print_setup_summary"),
            ):
                experiment.setup()
                save_checkpoint(experiment, "checkpoint.pt", 1, {})

            snapshot = experiment.run_dir / "graph.toml"
            self.assertEqual(load_toml_config(snapshot), raw)
            self.assertEqual(experiment.config.graph_path, snapshot.resolve())
            self.assertEqual(make_loaders.call_args.kwargs["graph_config"], snapshot.resolve())
            metadata = json.loads((experiment.run_dir / "config.json").read_text())
            checkpoint = torch.load(experiment.run_dir / "checkpoint.pt", weights_only=True)
            self.assertEqual(metadata["graph_path"], str(snapshot.resolve()))
            self.assertEqual(checkpoint["config"], metadata)

            source.write_text("invalid TOML [")
            saved = load_experiment_config(snapshot)
            self.assertEqual(saved.sample_rate_hz, 0.125)
            self.assertEqual(saved.window_seconds, 64)
            self.assertEqual(saved.stride_seconds, 32)
            self.assertEqual(saved.latent_dim, 4)
            self.assertEqual(load_checkpoint_config(checkpoint), saved)
            with patch("utils.masked_reconstruction_eval.WRStateSpaceDataset", return_value=dataset):
                with patch("utils.masked_reconstruction_eval.pd.read_csv", return_value=SimpleNamespace(
                    set_index=lambda _: SimpleNamespace(index=SimpleNamespace(has_duplicates=False))
                )):
                    evaluator = MaskedReconstructionEvaluator(experiment.run_dir / "checkpoint.pt", device="cpu")
            self.assertEqual(evaluator.config, saved)
            self.assertEqual(evaluator.config_path, snapshot.resolve())
            self.assertEqual(evaluator.encoder.window_samples, 8)
            self.assertEqual(evaluator.affine_scm_flow.latent_dim, 4)

            class TinyStream(torch.utils.data.Dataset):
                def __len__(self):
                    return 2

                def __getitem__(self, index):
                    return {
                        "x": torch.zeros(len(channels), 8),
                        "regime": torch.tensor(0),
                        "center_sec": torch.tensor(32.0 * index),
                    }

            with patch.object(evaluator, "make_streaming_dataset", return_value=TinyStream()):
                calibration = evaluator.calibrate_validation_thresholds(percentile=99, num_samples=10)
            evaluator.validate_calibration(calibration, num_samples=10, percentile=99)
            for field in ("sample_rate_hz", "window_seconds", "latent_dim", "affine_scm_flow_min_scale"):
                with self.subTest(calibration_setting=field):
                    evaluator.config = replace(saved, **{field: 2 * getattr(saved, field)})
                    with self.assertRaisesRegex(ValueError, "training_config"):
                        evaluator.validate_calibration(calibration, num_samples=10, percentile=99)
            evaluator.config = saved

            (experiment.run_dir / "config.json").write_text("invalid JSON")
            self.assertEqual(geometry_key(experiment.run_dir, "checkpoint.pt"), (0.125, 64, 32, 8))
            _, geometry, pair_channels = load_saved_setup(evaluator.config)
            self.assertEqual(geometry.window_samples, 8)
            self.assertEqual(pair_channels, channels)

            for key in checkpoint["config"]:
                if key != "graph_path":
                    with self.subTest(setting=key), self.assertRaisesRegex(AssertionError, "configuration mismatch"):
                        load_checkpoint_config({**checkpoint, "config": {**checkpoint["config"], key: "changed"}})

            original = snapshot.read_text()
            for old, new in (
                ('["C", "D"]', '["I", "D"]'),
                ('"min_scale" = 0.0001', '"min_scale" = 0.01'),
                ('"latent_dim" = 4', '"latent_dim" = 2'),
            ):
                with self.subTest(change=new):
                    assert old in original
                    snapshot.write_text(original.replace(old, new))
                    with patch("utils.masked_reconstruction_eval.WRStateSpaceDataset") as load_data:
                        with self.assertRaisesRegex(AssertionError, "Checkpoint"):
                            MaskedReconstructionEvaluator(experiment.run_dir / "checkpoint.pt", device="cpu")
                        load_data.assert_not_called()
            snapshot.write_text(original)

            relocated = root / "relocated.toml"
            relocated.write_text(original)
            self.assertEqual(load_checkpoint_config(checkpoint, relocated).graph_path, relocated.resolve())
            with self.assertRaisesRegex(AssertionError, "recorded graph"):
                load_checkpoint_config({"config": checkpoint["config"]})

    def test_snapshot_rejects_settings_that_differ_from_effective_config(self):
        config = load_experiment_config(GRAPH_PATH)
        raw = load_toml_config(GRAPH_PATH)
        raw["state_space"]["default_sample_rate_hz"] = 0.25
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(AssertionError, "differs from effective config"):
                save_run_config(config, raw, Path(directory) / "graph.toml")


if __name__ == "__main__":
    unittest.main()
