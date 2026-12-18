import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from main import load_graph_config, load_toml_config
from models import load_node_specs
from utils.checkpointing import load_checkpoint, load_checkpoint_config, save_checkpoint
from utils.curriculum import curriculum_phase_for_epoch
from utils.masked_reconstruction_eval import MaskedReconstructionEvaluator
from utils.wr_scm_flow_batch import compute_step_metrics, reconstruct_batch
from utils.wr_scm_flow_config import load_experiment_config
from utils.wr_scm_flow_setup import create_model_modules


class ContemporaneousTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.template = Path("configs/wr_engine_graph.toml").read_text()

    def make_experiment(self, enabled):
        path = self.root / f"graph_{enabled}.toml"
        path.write_text(self.template.replace(
            "contemporaneous = true", f"contemporaneous = {str(enabled).lower()}"
        ).replace("latent_dim = 8", "latent_dim = 2").replace("hidden_dim = 256", "hidden_dim = 8"))
        graph = load_graph_config(path)
        config = load_experiment_config(path)
        channels = graph.channel_order()
        specs = load_node_specs(path, channels)
        torch.manual_seed(17)
        encoder, flow, prior, decoder = create_model_modules(
            config, specs, len(channels), 4, 5, torch.device("cpu")
        )
        targets = graph.masked_reconstruction_nodes
        indices = tuple(i for spec in specs if spec.name in targets
                        for i in spec.channel_indices)
        modules = (encoder, flow, prior, decoder)
        return SimpleNamespace(
            config=config, graph=graph, node_specs=specs, channels=channels,
            raw_config=load_toml_config(path),
            encoder=encoder, affine_scm_flow=flow, temporal_prior=prior,
            decoder=decoder, device=torch.device("cpu"), require_ready=lambda: None,
            masked_reconstruction_node_names=targets,
            masked_reconstruction_channel_indices=indices,
            run_dir=self.root,
            curriculum_phase=lambda epoch: curriculum_phase_for_epoch(config, epoch),
            optimizer=torch.optim.Adam([p for m in modules for p in m.parameters()]),
        )

    def test_defaults_validation_and_stable_order(self):
        structured = self.make_experiment(True)
        temporal = self.make_experiment(False)
        self.assertEqual(structured.channels, temporal.channels)
        self.assertEqual(structured.graph.topological_order(), temporal.graph.topological_order())
        self.assertTrue(structured.graph.active_edges)
        self.assertEqual(temporal.graph.active_edges, ())
        self.assertTrue(all(not p for p in temporal.graph.parents().values()))
        self.assertTrue(all(not p for p in temporal.graph.children().values()))
        self.assertEqual(temporal.graph.to_summary_dict()["edges"], [])
        self.assertIn("M", temporal.affine_scm_flow.deterministic_node_names)
        self.assertTrue(temporal.affine_scm_flow.temporal_self_edges)
        self.assertTrue(temporal.temporal_prior.temporal_self_edges)
        for module in (temporal.affine_scm_flow, temporal.temporal_prior):
            self.assertFalse(module.contemporaneous)
            self.assertTrue(all(not parents for parents in module.parents.values()))
        legacy = self.root / "legacy.toml"
        legacy.write_text(self.template.replace("contemporaneous = true\n", ""))
        self.assertTrue(load_graph_config(legacy).state_space.contemporaneous)
        self.assertTrue(load_experiment_config(legacy).contemporaneous)
        for value in ('"false"', '0'):
            legacy.write_text(self.template.replace("contemporaneous = true", f"contemporaneous = {value}"))
            for loader in (load_graph_config, load_experiment_config):
                with self.assertRaisesRegex(ValueError, "must be a boolean"):
                    loader(legacy)

    def test_training_has_no_cross_sensor_path_and_backpropagates(self):
        exp = self.make_experiment(False)
        x = torch.randn(2, 3, len(exp.channels), 4)
        baseline = reconstruct_batch(exp, {"x": x}, compute_masked=True)
        changed = x.clone()
        changed[:, :, 0] += 10
        perturbed = reconstruct_batch(exp, {"x": changed}, compute_masked=True)
        for key in ("x_recon", "x_masked_recon"):
            torch.testing.assert_close(baseline[key][:, :, 1:], perturbed[key][:, :, 1:])
        for key in ("mu_z", "logvar_z", "prior_mu_z", "prior_logvar_z"):
            torch.testing.assert_close(baseline[key][:, :, 1:], perturbed[key][:, :, 1:])
        phase = SimpleNamespace(
            sample_epsilon=True, reconstruction_weight=1., z_kl_beta=.001,
            epsilon_kl_beta=.001, masked_reconstruction_weight=1.,
            masked_first_difference_weight=0., masked_target_z_kl_weight=.001,
        )
        metrics = compute_step_metrics(exp, {"x": x}, train=True, phase=phase)
        self.assertTrue(torch.isfinite(metrics["loss_tensor"]))
        metrics["loss_tensor"].backward()
        for module in (exp.encoder, exp.affine_scm_flow, exp.temporal_prior, exp.decoder):
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            self.assertTrue(grads)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        # The disconnected mediator has no loss path to observed predictions.
        self.assertTrue(all(p.grad is None or torch.count_nonzero(p.grad) == 0 for p in
                            exp.affine_scm_flow.initial_deterministic_mechanisms.parameters()))
        exp.optimizer.step()

    def test_structured_mode_retains_cross_sensor_dependence(self):
        exp = self.make_experiment(True)
        x = torch.randn(2, 3, len(exp.channels), 4)
        baseline = reconstruct_batch(exp, {"x": x}, compute_masked=True)
        changed = x.clone()
        changed[:, :, exp.channels.index("HirthThrottleP")] += 10
        perturbed = reconstruct_batch(exp, {"x": changed}, compute_masked=True)
        duration = exp.affine_scm_flow.observed_node_index["D"]
        self.assertFalse(torch.allclose(
            baseline["mu_z"][:, :, duration], perturbed["mu_z"][:, :, duration]
        ))

    def test_online_context_ignores_other_nodes_but_uses_own_history(self):
        exp = self.make_experiment(False)
        flow, prior = exp.affine_scm_flow, exp.temporal_prior
        states = torch.randn(2, len(exp.node_specs), 2)
        history = torch.randn(2, 2, requires_grad=True)
        noise = torch.randn(2, 2)
        name = exp.masked_reconstruction_node_names[0]
        factual = flow.transition_node(name, noise, states, history)["z"]
        predicted = prior.transition_node(name, states, history)
        torch.testing.assert_close(factual, flow.transition_node(name, noise, states + 100, history)["z"])
        changed = prior.transition_node(name, states + 100, history)
        for key in ("mean", "logvar"):
            torch.testing.assert_close(predicted[key], changed[key])
        for value in (factual, predicted["mean"]):
            gradient = torch.autograd.grad(value.sum(), history, retain_graph=True)[0]
            self.assertGreater(gradient.abs().sum().item(), 0.)

    def test_gated_predictions_have_no_cross_sensor_path(self):
        exp = self.make_experiment(False)
        evaluator = MaskedReconstructionEvaluator.__new__(MaskedReconstructionEvaluator)
        evaluator.__dict__.update(exp.__dict__)
        evaluator.target_node_names = exp.masked_reconstruction_node_names
        evaluator.target_channel_names = tuple(exp.channels[i] for i in exp.masked_reconstruction_channel_indices)
        evaluator.train_dataset = SimpleNamespace(
            window_samples=4, mean=np.zeros(len(exp.channels)), std=np.ones(len(exp.channels))
        )
        x = torch.randn(1, len(exp.channels), 4)
        previous = torch.randn(1, len(exp.node_specs), 2)
        def evaluate(current):
            return evaluator.gated_encoded_transition(
                x_current=current, previous_z_selected=previous, current_regime=None,
                current_center_sec=None,
                window_gate_thresholds={c: 0. for c in evaluator.target_channel_names},
                num_samples=7, interval_levels=(.5, .9), tail_samples=4,
                generator=torch.Generator().manual_seed(3),
            )
        baseline = evaluate(x)
        changed = x.clone()
        changed[:, 0] += 10
        perturbed = evaluate(changed)
        torch.testing.assert_close(baseline["median"], perturbed["median"])
        torch.testing.assert_close(baseline["selected_z"][:, 1:], perturbed["selected_z"][:, 1:])
        self.assertEqual(baseline["gated_node_flags"], perturbed["gated_node_flags"])

    def test_checkpoint_roundtrip_and_flag_mismatch(self):
        exp = self.make_experiment(False)
        save_checkpoint(exp, "checkpoint.pt", 1, {})
        path = self.root / "checkpoint.pt"
        saved = torch.load(path, weights_only=True)
        self.assertIs(saved["config"]["contemporaneous"], False)
        restored = self.make_experiment(False)
        load_checkpoint(restored, path)
        for key, value in exp.affine_scm_flow.state_dict().items():
            torch.testing.assert_close(value, restored.affine_scm_flow.state_dict()[key])
        self.assertEqual(load_checkpoint_config(saved), exp.config)
        for flag in (True, None):
            incompatible = dict(saved["config"])
            if flag is None:
                incompatible.pop("contemporaneous")
            else:
                incompatible["contemporaneous"] = flag
            with self.assertRaises(AssertionError):
                load_checkpoint_config({**saved, "config": incompatible})
        with self.assertRaisesRegex(AssertionError, "contemporaneous"):
            load_checkpoint(self.make_experiment(True), path)


if __name__ == "__main__":
    unittest.main()
