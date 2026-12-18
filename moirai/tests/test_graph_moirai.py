"""Exercise native Moirai masking, gradients, checkpointing, and gated chronology."""

import copy
import csv
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import torch
from torch.distributions import Normal

from main import load_toml_config
from moirai import REPO_ROOT, ROOT
from moirai.config import Config, config_from_args, output_path, save_checkpoint
from moirai.data import prediction_batches
from moirai.evaluate import calibrate, load_thresholds
from moirai.evaluate import main as evaluate_main
from moirai.train import main as train_main, parse_args
from moirai.wandb_logging import online_run
from moirai.model import GraphMoirai, MoiraiModule, load_checkpoint
from moirai.plot_rq1 import main as plot_main, reconstruction_figure
from utils.masked_reconstruction_eval import scale_normalized_crps, PREDICTIVE_SCALE_FLOOR_FRACTION
from uni2ts.distribution import StudentTOutput
from utils.anomaly_persistence import consecutive_persistence


def make_config(**overrides):
    raw = load_toml_config(REPO_ROOT / "configs/wr_engine_graph.toml")
    raw["state_space"].update(default_context_seconds=16, default_stride_seconds=16)
    return Config(
        graph_source=str(REPO_ROOT / "configs/wr_engine_graph.toml"), graph_config=raw,
        data_dir="unused", boundaries_csv="unused", pretrained="tiny-test",
        sample_rate_hz=0.5, window_seconds=16, stride_seconds=16, num_samples=8,
        **overrides,
    )


def make_model(config):
    # Use the actual native architecture with a small Student-t head so masking,
    # gradients, and save/load behavior are exercised without downloading weights.
    module = MoiraiModule(
        distr_output=StudentTOutput(), d_model=64, num_layers=1,
        patch_sizes=(8, 16), max_seq_len=64, attn_dropout_p=0.0, dropout_p=0.0,
    )
    return GraphMoirai(module, config, [0] * 10, [1] * 10).eval()


class TinyStream:
    file_path = ROOT / "tests" / "synthetic.txt"

    def __init__(self, samples=8):
        self.windows = torch.full((4, 10, samples), 5.0)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        return {"x": self.windows[index]}


class GraphMoiraiTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.config = make_config()
        self.model = make_model(self.config)
        self.history = torch.randn(2, 10, 8)
        self.current = torch.randn(2, 10, 8)

    def test_single_module_and_contracted_graph_inputs(self):
        self.assertEqual(self.model.targets, ["D", "F", "R", "Y"])
        self.assertEqual(set(self.model.context_nodes["D"]), {"C", "P"})
        self.assertEqual(self.model.context_nodes["F"], ["D"])
        self.assertEqual(set(self.model.context_nodes["R"]), {"I", "F"})
        self.assertEqual(set(self.model.context_nodes["Y"]), {"I", "F", "H", "E"})
        self.assertNotIn("M", self.model.context_nodes)
        for target in self.model.targets:
            batch = self.model.native_batch(self.history, self.current, target, supervision=True)
            # Only the target's current patches are masked; covariates remain visible.
            masked_ids = batch["variate_id"][batch["prediction_mask"]]
            self.assertTrue(torch.equal(masked_ids, torch.zeros_like(masked_ids)))
            self.assertEqual(int(batch["prediction_mask"].sum()), len(self.history))

    def test_current_target_and_descendants_cannot_leak_even_during_training(self):
        changed = self.current.clone()
        for name in ("D", "F", "R", "Y"):
            changed[:, self.model.target_indices[name]] += 10000
        first = self.model.module(**self.model.native_batch(self.history, self.current, "D", supervision=True))
        second = self.model.module(**self.model.native_batch(self.history, changed, "D", supervision=True))
        torch.testing.assert_close(first.mean, second.mean, rtol=0, atol=0)
        self.assertFalse(torch.equal(
            self.model.native_batch(self.history, self.current, "D", supervision=True)["target"],
            self.model.native_batch(self.history, changed, "D", supervision=True)["target"],
        ))  # Supervision changed, but predictions did not.

    def test_current_parent_window_is_present_and_unmasked(self):
        batch = self.model.native_batch(self.history, self.current, "F")
        parent_future = (batch["variate_id"] == 1) & (batch["time_id"] == 1)
        torch.testing.assert_close(batch["target"][parent_future][..., :8], self.current[:, self.model.target_indices["D"]].reshape(2, 8))
        self.assertFalse(bool(batch["prediction_mask"][parent_future].any()))

    def test_native_loss_updates_shared_weights(self):
        loss = sum(self.model.loss(self.history, self.current, target) for target in self.model.targets)
        loss.backward()
        gradient = self.model.module.mask_encoding.weight.grad
        self.assertTrue(bool(torch.isfinite(gradient).all()))
        self.assertGreater(float(gradient.norm()), 0)

    def test_lower_rate_windows_with_partial_patches(self):
        raw = copy.deepcopy(self.config.graph_config)
        raw["state_space"].update(default_sample_rate_hz=0.125, default_context_seconds=32, default_stride_seconds=32)
        config = replace(self.config, graph_config=raw, sample_rate_hz=0.125, window_seconds=32, stride_seconds=32, patch_size=None)
        self.assertEqual(config.patch_size, 4)
        with self.assertRaisesRegex(AssertionError, "Patch size 4 is unsupported"):
            make_model(config)
        config = replace(config, patch_size=8)  # Explicit override enables padded patches.
        model = make_model(config)
        history, current = torch.randn(1, 10, 4), torch.randn(1, 10, 4)
        batch = model.native_batch(history, current, "Y", supervision=True)
        # Padded positions must not contribute to the supervised likelihood.
        self.assertEqual(int((batch["prediction_mask"].unsqueeze(-1) & batch["observed_mask"]).sum()), 4)
        self.assertTrue(bool(torch.isfinite(model.loss(history, current, "Y"))))
        result = model.transition(history, current, config.num_samples)
        self.assertEqual(tuple(result["crps"].shape), (1, 4, 4))

    def test_predictive_scale_floor_matches_pic_vae_for_small_unit_channels(self):
        self.model.channel_std.fill_(0.01)
        with patch("moirai.model.scale_normalized_crps", wraps=scale_normalized_crps) as scorer:
            self.model.transition(self.history, self.current, self.config.num_samples)
        for call in scorer.call_args_list:
            floor = call.args[2]
            expected = torch.full_like(floor, 0.01).clamp_min(torch.finfo(floor.dtype).eps) * PREDICTIVE_SCALE_FLOOR_FRACTION
            torch.testing.assert_close(floor, expected, rtol=0, atol=0)

    def test_roots_use_only_their_own_history(self):
        raw = copy.deepcopy(self.config.graph_config)
        raw["graph"]["masked_reconstruction_nodes"] = ["C"]
        model = make_model(replace(self.config, graph_config=raw))
        self.assertEqual(model.context_nodes, {"C": []})
        first = model.module(**model.native_batch(self.history, self.current, "C"))
        second = model.module(**model.native_batch(self.history, self.current + 10000, "C"))
        torch.testing.assert_close(first.mean, second.mean, rtol=0, atol=0)

    def test_gate_replaces_parent_before_child_and_history_before_next_window(self):
        seen = []

        def deterministic_prediction(**batch):
            # Preserve the real task conversion but fix its predictive mean to
            # zero, making parent/history replacement observable and deterministic.
            seen.append({key: value.clone() for key, value in batch.items()})
            return Normal(torch.zeros_like(batch["target"]), torch.ones_like(batch["target"]))

        thresholds = torch.zeros(4)
        stream = TinyStream()
        with patch.object(self.model.module, "forward", side_effect=deterministic_prediction):
            batches = list(prediction_batches(self.model, stream, self.config, thresholds, gate=True, batch_size=1))
        # The second call predicts F: its current D covariate must already be replaced.
        f_batch = seen[1]
        current_d = (f_batch["variate_id"] == 1) & (f_batch["time_id"] == 1)
        self.assertTrue(bool((f_batch["target"][current_d] == 0).all()))
        # The fifth call predicts D in the next window, using the selected D history.
        d_next = seen[4]
        previous_d = (d_next["variate_id"] == 0) & ~d_next["prediction_mask"]
        self.assertTrue(bool((d_next["target"][previous_d] == 0).all()))
        for _, result in batches:
            self.assertTrue(bool(result["gate_applied"].all()))
            torch.testing.assert_close(result["selected"][:, self.model.output_indices], torch.zeros(1, 4, 8))
            # Trusted root measurements remain available.
            torch.testing.assert_close(result["selected"][:, :6], torch.full((1, 6, 8), 5.0))
        alerts, _, _ = consecutive_persistence(np.ones((3, 4), dtype=bool), required_steps=5)
        self.assertFalse(alerts.any())  # Gate acts immediately, independently of persistence.

        seen.clear()
        with patch.object(self.model.module, "forward", side_effect=deterministic_prediction):
            disabled = list(prediction_batches(self.model, stream, self.config, thresholds, gate=False, batch_size=1))
        self.assertFalse(bool(disabled[0][1]["gate_applied"].any()))
        torch.testing.assert_close(disabled[-1][1]["selected"], stream.windows[-1:])
        self.assertTrue(bool((seen[1]["target"][current_d][..., :self.model.patch_size] == 5).all()))

    def test_checkpoint_roundtrip_and_calibration_reject_mismatches(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as temporary:
            checkpoint = Path(temporary) / "checkpoint"
            save_checkpoint(self.model, checkpoint, self.config, 1, 1.0)
            loaded, config = load_checkpoint(checkpoint, "cpu")
            self.assertEqual(config, self.config)
            for original, restored in zip(self.model.module.parameters(), loaded.module.parameters()):
                torch.testing.assert_close(original, restored, rtol=0, atol=0)
            calibration = calibrate(loaded, [TinyStream()], config, checkpoint)
            path = Path(temporary) / "calibration.json"
            path.write_text(json.dumps(calibration))
            self.assertEqual(tuple(load_thresholds(path, loaded, config, checkpoint).shape), (4,))
            with self.assertRaisesRegex(AssertionError, "training_config"):
                load_thresholds(path, loaded, replace(config, learning_rate=1e-6), checkpoint)
            # Checkpoint identity includes both weights and the recorded run metadata.
            saved = json.loads((checkpoint / "run.json").read_text())
            saved["epoch"] += 1
            (checkpoint / "run.json").write_text(json.dumps(saved))
            with self.assertRaisesRegex(AssertionError, "checkpoint_sha256"):
                load_thresholds(path, loaded, config, checkpoint)

    def test_invalid_time_settings_and_external_output_paths_fail(self):
        with self.assertRaisesRegex(AssertionError, "non-overlapping"):
            replace(self.config, stride_seconds=8)
        with self.assertRaisesRegex(AssertionError, "whole samples"):
            replace(self.config, sample_rate_hz=0.3)
        with self.assertRaisesRegex(AssertionError, "outputs/"):
            output_path("moirai/should_not_be_an_output")

    def test_dedicated_toml_and_cli_overrides_are_recorded(self):
        source = ROOT / "moirai.toml"
        original = source.read_bytes()
        config = config_from_args(parse_args([]))
        self.assertNotIn("model", config.graph_config)
        self.assertNotIn("loss", config.graph_config)
        self.assertEqual(config.graph.masked_reconstruction_nodes, ("R", "D", "F", "Y"))
        self.assertEqual((config.sample_rate_hz, config.window_seconds, config.patch_size), (0.5, 32, 16))
        self.assertEqual((config.num_samples, config.threshold_percentile), (300, 99))
        self.assertTrue(config.wandb_enabled)
        self.assertEqual(config.wandb_project, "moirai_rq1")
        changed = config_from_args(parse_args([
            "--epochs", "3", "--learning-rate", "1e-6", "--window-seconds", "64",
            "--stride-seconds", "64", "--no-wandb", "--wandb-project", "another_project",
        ]))
        self.assertEqual((changed.epochs, changed.learning_rate, changed.patch_size), (3, 1e-6, 32))
        self.assertEqual(changed.graph_config["moirai"]["epochs"], changed.epochs)
        self.assertEqual(changed.graph_config["moirai"]["learning_rate"], changed.learning_rate)
        self.assertFalse(changed.wandb_enabled)
        self.assertEqual(changed.graph_config["wandb"]["project"], "another_project")
        self.assertEqual(source.read_bytes(), original)

    def test_logging_disabled_explicitly_and_connection_errors_propagate(self):
        sdk = MagicMock()
        sdk.init.side_effect = RuntimeError("connection failed")
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as temporary, patch.dict("sys.modules", {"wandb": sdk}):
            with online_run(self.config, Path(temporary)) as run:
                self.assertIsNone(run)
            sdk.init.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "connection failed"):
                with online_run(replace(self.config, wandb_enabled=True), Path(temporary)):
                    self.fail("A failed connection must not enter the logging context")
            self.assertEqual(sdk.init.call_args.kwargs["mode"], "online")

    def test_train_calibrate_and_both_evaluation_modes_end_to_end(self):
        # Synthetic logs use the real WR parser and every CLI stage. All fixture
        # files and artifacts are confined to outputs/ and removed afterwards.
        outputs = REPO_ROOT / "outputs" / "moirai"
        outputs.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=outputs) as temporary:
            base = Path(temporary)
            pretrained = base / "pretrained"
            self.model.module.save_pretrained(pretrained)
            graph = base / "moirai.toml"
            original = (ROOT / "moirai.toml").read_text()
            graph.write_text(original.replace("default_chunk_length = 8", "default_chunk_length = 2").replace("default_regular_chunk_stride = 8", "default_regular_chunk_stride = 2"))
            rows = []
            for split in ("train", "val", "test"):
                directory = base / "data" / split
                directory.mkdir(parents=True)
                run_id = f"{split}_synthetic"
                # Leave a partial tail to check full-file plotting separately
                # from complete-window scoring and the initial history window.
                times = pd.date_range("2026-01-01", periods=35, freq="2s")
                frame = pd.DataFrame({"Date(UTC)": times.strftime("%Y-%m-%d"), "Time(UTC)": times.strftime("%H:%M:%S")})
                for i, channel in enumerate(self.model.channels):
                    frame[channel] = 100 * (i + 1) + np.sin(np.arange(35) / 4 + i)
                frame.to_csv(directory / f"{run_id}.txt", sep=" ", index=False)
                rows.append({"run_id": run_id, **{f"boundary_{i}_sec": value for i, value in enumerate((8, 16, 48, 56), 1)}})
            boundaries = base / "boundaries.csv"
            # Only training needs annotations. Epoch-level validation must work
            # without boundary rows for its files.
            pd.DataFrame(rows[:1]).to_csv(boundaries, index=False)
            run = base / "run"
            # Exercise online logging and reattachment without creating real
            # W&B runs or requiring network access in the synthetic test.
            online = MagicMock()
            online.entity = "anonymous-team"
            online.project = "moirai_rq1"
            online.id = "synthetic-test"
            online.summary = {}
            online.__enter__.return_value = online
            online.__exit__.return_value = False
            sdk = MagicMock()
            sdk.init.return_value = online
            with patch.dict("sys.modules", {"wandb": sdk}):
                train_main([
                    "--config", str(graph), "--pretrained", str(pretrained),
                    "--data-dir", str(base / "data"), "--boundaries-csv", str(boundaries),
                    "--window-seconds", "32", "--stride-seconds", "32",
                    "--epochs", "1", "--batch-size", "2", "--num-samples", "8",
                    "--device", "cpu", "--output-dir", str(run),
                ])
            checkpoint = run / "checkpoint"
            self.assertTrue((checkpoint / "model.safetensors").is_file())
            self.assertIn("samples/window: 16", (run / "train.log").read_text())
            saved = json.loads((checkpoint / "run.json").read_text())
            self.assertEqual(saved["wandb"]["id"], online.id)
            self.assertEqual(online.summary["best_epoch"], 1)
            self.assertEqual(online.log.call_args.args[0]["epoch"], 1)
            # Standalone calibration/evaluation must also work when the saved
            # training CSV no longer exists; normalization is checkpointed.
            boundaries.unlink()
            graph.unlink()
            evaluate_main(["calibrate", "--checkpoint", str(checkpoint)])
            with patch.dict("sys.modules", {"wandb": sdk}):
                for mode in ("--no-gate", "--gate"):
                    evaluate_main(["evaluate", "--checkpoint", str(checkpoint), mode])
            off = json.loads((run / "test_gate_off" / "results.json").read_text())
            on = json.loads((run / "test_gate_on" / "results.json").read_text())
            self.assertFalse(off["gate"])
            self.assertTrue(on["gate"])
            self.assertEqual(off["checkpoint_sha256"], on["checkpoint_sha256"])
            self.assertEqual(off["training_config"], on["training_config"])
            self.assertEqual(off["training_config"]["patch_size"], 16)
            self.assertEqual(off["files"][0]["samples"], 16)
            self.assertEqual(off["files"][0]["file_samples"], 35)
            self.assertEqual(off["split"], "test")
            self.assertEqual(off["trace_units"], "physical")
            self.assertEqual(sdk.init.call_count, 3)
            first, *evaluations = sdk.init.call_args_list
            self.assertEqual(first.kwargs["mode"], "online")
            self.assertEqual(first.kwargs["resume"], "never")
            for call in evaluations:
                self.assertEqual(call.kwargs["mode"], "online")
                self.assertEqual(call.kwargs["resume"], "must")
                self.assertEqual(call.kwargs["id"], online.id)
                self.assertEqual(call.kwargs["project"], online.project)
            for mode, result in (("off", off), ("on", on)):
                self.assertEqual(online.summary[f"test/gate_{mode}/standardized_crps"], result["standardized_crps"])
                for channel in result["channels"]:
                    self.assertEqual(online.summary[f"test/gate_{mode}/{channel}/crps"], result["metrics"][channel]["crps"])
            for channel in off["channels"]:
                self.assertEqual(off["metrics"][channel]["gated_windows"], 0)
            with np.load(run / "test_gate_off" / "test_synthetic.npz") as trace:
                expected = frame[off["channels"]].to_numpy()
                np.testing.assert_allclose(trace["full_observed"], expected, rtol=1e-6)
                np.testing.assert_allclose(trace["observed"], expected[16:32], rtol=1e-6)
                figure = reconstruction_figure(trace, 0, off["channels"][0], "D", "test_synthetic")
                observed_line, prediction_line = figure.axes[0].lines
                np.testing.assert_allclose(observed_line.get_ydata(), expected[:, 0], rtol=1e-6)
                np.testing.assert_allclose(prediction_line.get_xdata(), trace["full_time_sec"][16:32])
                from matplotlib import pyplot as plt
                plt.close(figure)
            plot_main(["--evaluation-dir", str(run / "test_gate_off")])
            plots = run / "test_gate_off" / "plots"
            self.assertEqual(len(list(plots.rglob("*.png"))), 4)
            self.assertEqual(len(list(plots.rglob("*.pdf"))), 4)
            with (plots / "rq1_metrics.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["channel"] for row in rows], off["channels"])
            for row in rows:
                self.assertEqual(float(row["crps"]), off["metrics"][row["channel"]]["crps"])


if __name__ == "__main__":
    unittest.main()
