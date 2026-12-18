#!/usr/bin/env python3
"""Export the current checkpoint's stateful anomaly monitor to ONNX.

Two graphs mirror streaming inference: initialize.onnx encodes the first clean
window; step.onnx scores and gates every later window. The caller keeps the
returned selected_z, supplies standard-normal prior_noise, and counts
consecutive flags for persistence. Inputs and outputs use float32.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.affine_scm_flow import concat_context  # noqa: E402
from utils.masked_reconstruction_eval import MaskedReconstructionEvaluator  # noqa: E402


class StreamingModel(nn.Module):
    """The four learned modules plus fixed training normalization statistics."""

    def __init__(self, evaluator: MaskedReconstructionEvaluator, draws: int):
        super().__init__()
        if evaluator.config.scm_condition_on_regime or evaluator.temporal_prior.condition_on_elapsed_time:
            raise ValueError("This exporter requires an unconditioned checkpoint")
        self.encoder = evaluator.encoder
        self.scm = evaluator.affine_scm_flow
        self.prior = evaluator.temporal_prior
        self.decoder = evaluator.decoder
        self.specs = evaluator.node_specs
        self.targets = evaluator.target_node_names
        self.noise_nodes = tuple(spec.name for spec in self.specs if spec.name in self.targets)
        spec_by_name = {spec.name: spec for spec in self.specs}
        self.target_offsets = {}
        offset = 0
        for name in self.targets:
            self.target_offsets[name] = offset
            offset += len(spec_by_name[name].channels)
        self.normalize = evaluator.config.normalize
        self.draws = draws
        self.tail_samples = evaluator.transition_stride_samples
        self.window_samples = evaluator.train_dataset.window_samples
        self.latent_dim = evaluator.config.latent_dim
        self.register_buffer("mean", torch.as_tensor(evaluator.train_dataset.mean, dtype=torch.float32)[None, :, None])
        self.register_buffer("std", torch.as_tensor(evaluator.train_dataset.std, dtype=torch.float32)[None, :, None])
        rank = 2 * torch.arange(draws, dtype=torch.float32) - draws + 1
        self.register_buffer("crps_rank", rank[:, None, None, None] / (draws * draws))

    def normalized(self, raw_window: torch.Tensor) -> torch.Tensor:
        return (raw_window - self.mean) / self.std if self.normalize else raw_window

    def epsilon_mean(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x.unsqueeze(1))["mu_epsilon"][:, 0]


class InitializeWindow(StreamingModel):
    """Return the causal state for the first, unscored window."""

    def forward(self, raw_window: torch.Tensor) -> torch.Tensor:
        epsilon = self.epsilon_mean(self.normalized(raw_window))
        states = {}
        for spec in self.specs:
            context = concat_context([states[parent] for parent in self.scm.parents[spec.name]], epsilon)
            if spec.is_observed:
                mechanism = self.scm.initial_mechanisms[spec.name]
                states[spec.name] = mechanism.forward_from_epsilon(
                    epsilon[:, spec.observed_index, :], context,
                )[0]
            else:
                states[spec.name] = self.scm.initial_deterministic_mechanisms[spec.name](context)
        return torch.stack([states[spec.name] for spec in self.specs], dim=1)


class GatedWindow(StreamingModel):
    """Run one transition, sampling and scoring targets before state selection."""

    def forward(
        self,
        raw_window: torch.Tensor,
        previous_z: torch.Tensor,
        prior_noise: torch.Tensor,
        thresholds: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        # prior_noise: [target_nodes in graph order, draws, 1, latent_dim].
        x = self.normalized(raw_window)
        epsilon = self.epsilon_mean(x)
        states = {}
        samples_by_node = {}
        observed_by_node = {}
        crps_by_node = {}
        scores_by_node = {}
        flags_by_node = {}

        for node_index, spec in enumerate(self.specs):
            name = spec.name
            previous_i = previous_z[:, node_index, :]
            parts = [states[parent] for parent in self.scm.parents[name]]
            if self.scm.temporal_self_edges:
                parts.append(previous_i)
            context = concat_context(parts, x)

            if not spec.is_observed:
                mechanism = (
                    self.scm.transition_deterministic_mechanisms[name]
                    if self.scm.temporal_self_edges
                    else self.scm.initial_deterministic_mechanisms[name]
                )
                states[name] = mechanism(context)
                continue

            mechanism = (
                self.scm.transition_mechanisms[name]
                if self.scm.temporal_self_edges
                else self.scm.initial_mechanisms[name]
            )
            factual = mechanism.forward_from_epsilon(
                epsilon[:, spec.observed_index, :], context,
            )[0]
            if name not in self.targets:
                states[name] = factual
                continue

            # The prior reads the already selected parents and previous state.
            selected = torch.stack(
                [states[other.name] if other.name in states else torch.zeros_like(previous_i)
                 for other in self.specs], dim=1,
            )
            parameters = self.prior.transition_node(name, selected, previous_i)
            mean, logvar = parameters["mean"], parameters["logvar"]
            target_index = self.noise_nodes.index(name)
            sampled_z = mean.unsqueeze(0) + torch.exp(0.5 * logvar).unsqueeze(0) * prior_noise[target_index]
            draws = self.decoder.decode_node(
                name, sampled_z.reshape(self.draws, 1, self.latent_dim),
            )[:, 0].unsqueeze(1)

            indices = list(spec.channel_indices)
            observed = x[:, indices, :]
            channel_mean = self.mean[:, indices, :]
            channel_std = self.std[:, indices, :]
            if self.normalize:
                observed = observed * channel_std + channel_mean
                draws = draws * channel_std.unsqueeze(0) + channel_mean.unsqueeze(0)

            sorted_draws = draws.sort(dim=0).values
            crps = (draws - observed.unsqueeze(0)).abs().mean(dim=0)
            crps = crps - (sorted_draws * self.crps_rank).sum(dim=0)
            floor = channel_std.abs().clamp_min(torch.finfo(x.dtype).eps) * 1e-6
            normalized_crps = crps / draws.std(dim=0, correction=0).clamp_min(floor)
            sorted_tail = normalized_crps[..., -self.tail_samples:].sort(dim=-1).values
            middle = self.tail_samples // 2
            score = (
                sorted_tail[..., middle] if self.tail_samples % 2
                else (sorted_tail[..., middle - 1] + sorted_tail[..., middle]) * 0.5
            )
            offset = self.target_offsets[name]
            node_thresholds = thresholds[offset:offset + len(indices)]
            flagged = (score >= node_thresholds.unsqueeze(0)).any(dim=1)
            states[name] = torch.where(flagged[:, None], mean, factual)
            samples_by_node[name] = draws
            observed_by_node[name] = observed
            crps_by_node[name] = crps
            scores_by_node[name] = score
            flags_by_node[name] = flagged

        ordered = self.targets
        all_draws = torch.cat([samples_by_node[name] for name in ordered], dim=2)
        # The sample median uses the same linear midpoint as torch.quantile(.5).
        sorted_draws = all_draws.sort(dim=0).values
        middle = self.draws // 2
        median = (
            sorted_draws[middle] if self.draws % 2
            else (sorted_draws[middle - 1] + sorted_draws[middle]) * 0.5
        )
        return (
            torch.stack([states[spec.name] for spec in self.specs], dim=1),
            torch.cat([observed_by_node[name] for name in ordered], dim=1),
            median,
            torch.cat([crps_by_node[name] for name in ordered], dim=1),
            torch.cat([scores_by_node[name] for name in ordered], dim=1),
            torch.stack([flags_by_node[name] for name in ordered], dim=1),
            all_draws,
        )


STEP_OUTPUTS = (
    "selected_z", "observed", "median", "crps", "gate_scores", "gate_flags", "predictive_draws",
)


def load_calibration(path: Path) -> tuple[int, dict[str, dict]]:
    if not path.is_file():
        raise FileNotFoundError(f"Calibration not found: {path}; pass --calibration")
    calibrations = json.loads(path.read_text())
    if "window_gate_thresholds" in calibrations:
        calibrations = {str(calibrations["percentile"]): calibrations}
    counts = {int(value["num_samples"]) for value in calibrations.values()}
    if len(counts) != 1:
        raise ValueError("All calibrations must use the same predictive draw count")
    return counts.pop(), calibrations


def check_parity(model, onnx_path: Path, inputs: tuple, output_names: tuple[str, ...]) -> dict:
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    errors = {}
    cases = {"normal": inputs}
    if isinstance(model, GatedWindow):
        cases["all_gated"] = (*inputs[:-1], torch.zeros_like(inputs[-1]))
        cases["different_noise"] = (inputs[0], inputs[1], inputs[2] * 0.5, inputs[3])
    for case, case_inputs in cases.items():
        with torch.inference_mode():
            expected = model(*case_inputs)
        if not isinstance(expected, tuple):
            expected = (expected,)
        feed = {
            arg.name: value.numpy()
            for arg, value in zip(session.get_inputs(), case_inputs, strict=True)
        }
        actual = session.run(list(output_names), feed)
        for name, reference, result in zip(output_names, expected, actual, strict=True):
            reference = reference.detach().numpy()
            if reference.shape != result.shape or not np.isfinite(result).all():
                raise RuntimeError(f"Invalid ONNX output: {case}/{name}")
            error = (
                float(np.max(reference != result)) if reference.dtype == np.bool_
                else float(np.max(np.abs(reference - result)))
            )
            errors[f"{case}_{name}"] = error
            atol = 1e-2 if name in ("predictive_draws", "median") else 1e-3
            if not np.allclose(reference, result, atol=atol, rtol=1e-3):
                raise RuntimeError(f"ONNX parity failed for {case}/{name}: max error {error:g}")
    return errors


def check_evaluator(
    evaluator: MaskedReconstructionEvaluator,
    initialize: InitializeWindow,
    step: GatedWindow,
    dataset,
    first_window: torch.Tensor,
    next_window: torch.Tensor,
    noise: torch.Tensor,
    calibrated_thresholds: torch.Tensor,
) -> dict:
    """Check the exported computation against the actual gated evaluator."""

    with torch.inference_mode():
        reference_initial = evaluator.encode_observed_sequence(
            dataset[0]["x"].unsqueeze(0),
        )
        initial = initialize(first_window)
    if not torch.allclose(initial, reference_initial, atol=1e-5, rtol=1e-5):
        raise RuntimeError("ONNX initialization does not match the streaming evaluator")

    cases = {"calibrated": calibrated_thresholds, "all_gated": torch.zeros_like(calibrated_thresholds)}
    errors = {}
    for case, thresholds in cases.items():
        threshold_map = {
            name: float(value) for name, value in zip(evaluator.target_channel_names, thresholds, strict=True)
        }
        with torch.inference_mode():
            reference = evaluator.gated_encoded_transition(
                x_current=dataset[1]["x"].unsqueeze(0),
                previous_z_selected=reference_initial,
                current_regime=None,
                current_center_sec=None,
                window_gate_thresholds=threshold_map,
                tail_samples=evaluator.transition_stride_samples,
                num_samples=step.draws,
                interval_levels=(0.9,),
                generator=torch.Generator().manual_seed(20260923),
            )
            actual = step(next_window, initial, noise, thresholds)
        expected = (
            reference["selected_z"],
            reference["observed"],
            reference["median"],
            reference["crps"],
            torch.tensor([[reference["window_gate_scores"][name] for name in evaluator.target_channel_names]]),
            torch.tensor([[reference["gated_node_flags"][name] for name in evaluator.target_node_names]]),
        )
        for name, produced, truth in zip(STEP_OUTPUTS, actual, expected, strict=False):
            if name == "gate_flags":
                if not torch.equal(produced, truth):
                    raise RuntimeError(f"{case}: ONNX gate flags differ from the evaluator")
            else:
                error = float((produced - truth).abs().max())
                errors[f"{case}_{name}"] = error
                if not torch.allclose(produced, truth, atol=1e-3, rtol=1e-3):
                    raise RuntimeError(f"{case}: {name} differs from the evaluator: {error:g}")
    return errors


def export_graph(model, inputs, path: Path, input_names: tuple[str, ...], output_names: tuple[str, ...]) -> dict:
    import onnx

    with torch.inference_mode():
        torch.onnx.export(
            model, inputs, path, input_names=input_names, output_names=output_names,
            opset_version=18, dynamo=True, external_data=False,
        )
    onnx.checker.check_model(str(path))
    return check_parity(model, path, inputs, output_names)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Training TOML (defaults to checkpoint reference)")
    parser.add_argument("--calibration", type=Path, help="Validation CRPS calibration JSON")
    parser.add_argument("--output-dir", type=Path, help="Defaults to CHECKPOINT_DIR/onnx")
    args = parser.parse_args()

    checkpoint = args.checkpoint.resolve()
    calibration_path = args.calibration or checkpoint.parent / "masked_crps_calibrations.json"
    draws, calibrations = load_calibration(calibration_path)
    evaluator = MaskedReconstructionEvaluator(checkpoint, config_path=args.config, device="cpu")
    for value in calibrations.values():
        evaluator.validate_calibration(value, num_samples=draws, percentile=float(value["percentile"]))

    initialize = InitializeWindow(evaluator, draws).eval()
    step = GatedWindow(evaluator, draws).eval()
    target_channels = evaluator.target_channel_names
    first = calibrations.get("95") or next(iter(calibrations.values()))
    thresholds = torch.tensor(
        [first["window_gate_thresholds"][name] for name in target_channels], dtype=torch.float32,
    )
    # Use real adjacent validation windows, not an all-zero tracing example.
    validation_file = next(iter(sorted((evaluator.config.data_dir / "val").glob("*.txt"))))
    dataset = evaluator.make_streaming_dataset(validation_file, evaluator.transition_stride_samples)
    raw = torch.as_tensor(dataset.raw_x, dtype=torch.float32)
    start0, start1 = dataset.window_starts[:2]
    window_size = dataset.window_samples
    first_window = raw[start0:start0 + window_size].T.unsqueeze(0).contiguous()
    next_window = raw[start1:start1 + window_size].T.unsqueeze(0).contiguous()
    generator = torch.Generator().manual_seed(20260923)
    noise = torch.stack(
        [torch.randn(draws, 1, evaluator.config.latent_dim, generator=generator)
         for _ in step.noise_nodes],
    )
    output_dir = args.output_dir or checkpoint.parent / "onnx"
    output_dir.mkdir(parents=True, exist_ok=True)
    initial_path = output_dir / "initialize.onnx"
    step_path = output_dir / "step.onnx"
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model_error = check_evaluator(
        evaluator, initialize, step, dataset, first_window, next_window, noise, thresholds,
    )
    initial_error = export_graph(initialize, (first_window,), initial_path, ("raw_window",), ("initial_z",))
    with torch.inference_mode():
        previous = initialize(first_window)
    step_error = export_graph(
        step, (next_window, previous, noise, thresholds), step_path,
        ("raw_window", "previous_z", "prior_noise", "thresholds"), STEP_OUTPUTS,
    )
    metadata = {
        "checkpoint": str(checkpoint),
        "calibration": str(calibration_path.resolve()),
        "channels": list(evaluator.channels),
        "target_nodes": list(evaluator.target_node_names),
        "noise_node_order": list(step.noise_nodes),
        "target_channels": list(target_channels),
        "state_nodes": list(evaluator.affine_scm_flow.node_names),
        "input_units": "physical",
        "normalization_embedded": True,
        "opset": 18,
        "window_samples": window_size,
        "stride_samples": evaluator.transition_stride_samples,
        "latent_dim": evaluator.config.latent_dim,
        "draws": draws,
        "thresholds_by_percentile": {
            str(value["percentile"]): [value["window_gate_thresholds"][name] for name in target_channels]
            for value in calibrations.values()
        },
        "initial_inputs": ["raw_window"],
        "initial_input_shapes": {"raw_window": [1, len(evaluator.channels), window_size]},
        "initial_outputs": ["initial_z"],
        "step_inputs": ["raw_window", "previous_z", "prior_noise", "thresholds"],
        "step_input_shapes": {
            "raw_window": [1, len(evaluator.channels), window_size],
            "previous_z": [1, len(evaluator.node_specs), evaluator.config.latent_dim],
            "prior_noise": [len(step.noise_nodes), draws, 1, evaluator.config.latent_dim],
            "thresholds": [len(target_channels)],
        },
        "step_outputs": list(STEP_OUTPUTS),
        "parity_max_abs_error": {**initial_error, **step_error},
        "evaluator_max_abs_error": model_error,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Exported and verified {initial_path} and {step_path}")
    print(f"Input order and thresholds: {output_dir / 'metadata.json'}")


if __name__ == "__main__":
    main()
