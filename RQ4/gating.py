"""Change state selection while leaving the RQ2 experiment unchanged."""

import torch

from RQ2.common import ANOMALY_TYPES
from RQ2.persistent_anomalies import CorruptedStreamingDataset, PERSISTENCE_WINDOWS
from utils.masked_reconstruction_eval import (
    MaskedReconstructionEvaluator, PREDICTIVE_SCALE_FLOOR_FRACTION,
    new_tail_median_score, scale_normalized_crps,
)


POLICIES = ("gate", "no_gate", "oracle_gate")


class PolicyEvaluator(MaskedReconstructionEvaluator):
    """Use RQ2's existing driver with an alternative per-window transition."""

    policy = "gate"

    def predict_streaming_step(
        self, dataset, step_index, previous_z_selected, window_gate_thresholds,
        num_samples, interval_levels, generator, return_diagnostics=True,
    ):
        if self.policy == "gate":
            # This is the original RQ2 path, including its scoring and RNG use.
            return super().predict_streaming_step(
                dataset=dataset, step_index=step_index, previous_z_selected=previous_z_selected,
                window_gate_thresholds=window_gate_thresholds, num_samples=num_samples,
                interval_levels=interval_levels, generator=generator, return_diagnostics=return_diagnostics,
            )

        assert self.policy in POLICIES
        assert not return_diagnostics, "RQ4 uses RQ2's metric-only evaluation"
        assert isinstance(dataset, CorruptedStreamingDataset)
        # Read exactly once: a second read would draw different Gaussian noise.
        item = dataset[step_index]
        corrupted_channel = None
        if step_index in dataset.episode_by_window and dataset.changed_by_window[step_index]:
            corrupted_channel = self.channels[dataset.channel_index]
        return select_states(
            self, item, previous_z_selected, self.policy, corrupted_channel,
            window_gate_thresholds, num_samples, dataset.streaming_stride_samples, generator,
        )


@torch.no_grad()
def select_states(evaluator, item, previous_z, policy, corrupted_channel, thresholds, num_samples, tail_samples, generator):
    """Score every target normally; change only which latent state propagates."""

    assert policy in ("no_gate", "oracle_gate") and num_samples >= 2
    assert previous_z.shape == (1, len(evaluator.node_specs), evaluator.config.latent_dim)
    x = item["x"].unsqueeze(0).to(evaluator.device)
    previous_z = previous_z.to(evaluator.device)
    mu_epsilon = evaluator.encoder(x.unsqueeze(1))["mu_epsilon"][:, 0]
    regime = item["regime"].reshape(1).to(evaluator.device) if evaluator.config.scm_condition_on_regime else None
    center = item["center_sec"].reshape(1).to(evaluator.device, dtype=previous_z.dtype) if evaluator.temporal_prior.condition_on_elapsed_time else None
    specs = {spec.name: spec for spec in evaluator.node_specs}
    selected_z = torch.zeros_like(previous_z)
    flags = {}

    for index, name in enumerate(evaluator.affine_scm_flow.node_names):
        spec = specs[name]
        context = dict(
            node_name=name, current_states=selected_z,
            previous_state=previous_z[:, index], regime=regime,
        )
        if not spec.is_observed:
            # Deterministic M uses the states already selected for its parents.
            selected_z[:, index] = evaluator.affine_scm_flow.transition_deterministic_node(**context)["z"]
            continue
        factual = evaluator.affine_scm_flow.transition_node(
            **context, epsilon=mu_epsilon[:, evaluator.affine_scm_flow.observed_node_index[name]],
        )["z"]
        if name not in evaluator.target_node_names:
            selected_z[:, index] = factual
            continue

        prior = evaluator.temporal_prior.transition_node(**context, center_sec=center)
        noise = torch.randn(
            (num_samples,) + prior["mean"].shape, device=evaluator.device,
            dtype=prior["mean"].dtype, generator=generator,
        )
        samples = prior["mean"][None] + torch.exp(0.5 * prior["logvar"])[None] * noise
        decoded = evaluator.decoder.decode_node(name, samples.reshape(num_samples, 1, evaluator.config.latent_dim))[:, 0]
        decoded = decoded.reshape(num_samples, 1, len(spec.channels), evaluator.train_dataset.window_samples)
        channels = list(spec.channel_indices)
        std = torch.as_tensor(evaluator.train_dataset.std[channels], device=evaluator.device, dtype=x.dtype)[None, :, None]
        mean = torch.as_tensor(evaluator.train_dataset.mean[channels], device=evaluator.device, dtype=x.dtype)[None, :, None]
        observed = x[:, channels]
        if evaluator.config.normalize:
            decoded = decoded * std[None] + mean[None]
            observed = observed * std + mean
        assert torch.isfinite(decoded).all(), f"Nonfinite prediction at {name}"
        _, normalized_crps = scale_normalized_crps(
            decoded, observed,
            std.abs().clamp_min(torch.finfo(x.dtype).eps) * PREDICTIVE_SCALE_FLOOR_FRACTION,
        )
        scores = new_tail_median_score(normalized_crps, tail_samples)[0]
        threshold = torch.tensor([thresholds[channel] for channel in spec.channels], device=evaluator.device, dtype=scores.dtype)
        assert torch.isfinite(scores).all() and torch.isfinite(threshold).all() and (threshold >= 0).all()
        flags[name] = bool((scores >= threshold).any())

        reject = policy == "oracle_gate" and corrupted_channel in spec.channels
        selected_z[:, index] = prior["mean"] if reject else factual

    assert torch.isfinite(selected_z).all(), "Nonfinite selected latent state"
    # RQ2 calls these 'gated_node_flags', but here they remain CRPS detections.
    # Returning oracle routing labels would manufacture perfect TPR/FPR values.
    return {"selected_z": selected_z, "gated_node_flags": flags}


def paper_table(evaluator, aggregate_rows, percentiles):
    """Reproduce the paper's node/type rows and percentile/persistence columns."""

    lookup = {
        (row["anomaly_type"], row["injected_sensor"], row["reported_sensor"], row["threshold_percentile"], row["persistence"]): row
        for row in aggregate_rows
    }
    assert len(lookup) == len(aggregate_rows)
    nodes = {channel: spec.name for spec in evaluator.node_specs for channel in spec.channels}
    rows = []
    for sensor in evaluator.target_channel_names:
        for anomaly in ("clean", *ANOMALY_TYPES):
            injected = "none" if anomaly == "clean" else sensor
            row = dict(node=nodes[sensor], sensor=sensor, anomaly=anomaly)
            for percentile in percentiles:
                for persistence in PERSISTENCE_WINDOWS:
                    counts = lookup[anomaly, injected, sensor, percentile, persistence]
                    for label, metric in (("tpr", "pooled_fault_alert_rate"), ("fpr", "pooled_false_alert_rate")):
                        value = counts[metric]
                        row[f"p{percentile:g}_rho{persistence}_{label}_percent"] = None if value is None else 100 * value
            rows.append(row)
    return rows
