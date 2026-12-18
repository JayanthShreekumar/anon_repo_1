"""One direct-noise ICM-VAE batch forward pass and its losses."""

from __future__ import annotations

from typing import Any

import torch

from losses import (
    icm_state_space_vae_loss,
    masked_first_difference_mse,
    masked_reconstruction_mse,
    masked_target_dynamic_kl,
    reparameterize_gaussian,
)


def reconstruct_batch(
    experiment,
    batch: dict[str, Any],
    sample_epsilon: bool = False,
    compute_masked: bool = False,
) -> dict[str, torch.Tensor]:
    """Run ``x -> q(epsilon|x) -> SCM -> z -> decoder`` for one batch."""

    experiment.require_ready()
    assert experiment.encoder is not None
    assert experiment.affine_scm_flow is not None
    assert experiment.temporal_prior is not None
    assert experiment.decoder is not None

    x = batch["x"].to(experiment.device, non_blocking=True)
    regime = batch.get("regime")
    if regime is not None:
        regime = regime.to(experiment.device, non_blocking=True)
    elif experiment.config.scm_condition_on_regime:
        raise ValueError("Regime-conditioned SCM requires batch['regime']")
    center_sec = None
    if experiment.config.temporal_prior_condition_on_elapsed_time:
        center_sec = batch.get("center_sec")
        if center_sec is None:
            raise ValueError(
                "Elapsed-time-conditioned prior requires batch['center_sec']"
            )
        center_sec = center_sec.to(experiment.device, non_blocking=True)

    # The encoder is called independently for every observed node-window. Its
    # outputs use the compact observed-node axis; deterministic latent nodes do
    # not have exogenous noise.
    posterior = experiment.encoder(x)
    mu_epsilon = posterior["mu_epsilon"]
    logvar_epsilon = posterior["logvar_epsilon"]
    epsilon = reparameterize_gaussian(
        mu_epsilon,
        logvar_epsilon,
        sample=sample_epsilon,
    )

    # The SCM introduces graph and temporal dependence while constructing full
    # graph state z. Its affine parameters retain the observed-node axis.
    flow = experiment.affine_scm_flow.forward_from_epsilon(epsilon, regime=regime)
    z = flow["z"]
    flow_loc = flow["loc"]
    flow_scale = flow["scale"]

    # For fixed causal context, an affine transform of a diagonal Gaussian is
    # another diagonal Gaussian.  These parameters define the local q(z_i,k)
    # used by the analytic dynamic KL.
    mu_z = flow_loc + flow_scale * mu_epsilon
    logvar_z = logvar_epsilon + 2.0 * torch.log(flow_scale)

    prior = experiment.temporal_prior(
        z,
        regime=regime,
        center_sec=center_sec,
    )
    prior_mu_z = prior["mean"]
    prior_logvar_z = prior["logvar"]

    x_recon = experiment.decoder(z)["x_recon"]
    if not isinstance(x_recon, torch.Tensor):
        raise TypeError("Decoder returned an invalid reconstruction")

    outputs = {
        "x": x,
        "x_recon": x_recon,
        "epsilon": epsilon,
        "mu_epsilon": mu_epsilon,
        "logvar_epsilon": logvar_epsilon,
        "z": z,
        "mu_z": mu_z,
        "logvar_z": logvar_z,
        "prior_mu_z": prior_mu_z,
        "prior_logvar_z": prior_logvar_z,
        "flow_loc": flow_loc,
        "flow_scale": flow_scale,
    }

    if compute_masked:
        if not experiment.config.masked_reconstruction_enabled:
            raise RuntimeError("Masked reconstruction is disabled")

        # Masked prediction must not use the current target epsilon.  Construct
        # the observed causal trajectory from posterior means, replace target z
        # by the temporal-prior mean, and decode that replacement.
        mean_flow = experiment.affine_scm_flow.forward_from_epsilon(
            mu_epsilon,
            regime=regime,
        )
        z_observed = mean_flow["z"]
        masked = experiment.temporal_prior.masked_states(
            z_observed=z_observed,
            target_node_names=experiment.masked_reconstruction_node_names,
            regime=regime,
            use_observed_target_history=(
                experiment.config.masked_reconstruction_use_observed_target_history
            ),
            center_sec=center_sec,
        )
        z_masked = masked["z"]
        x_masked_recon = experiment.decoder(z_masked)["x_recon"]
        if not isinstance(x_masked_recon, torch.Tensor):
            raise TypeError("Decoder returned an invalid masked reconstruction")
        outputs["z_observed"] = z_observed
        outputs["z_masked"] = z_masked
        outputs["masked_prior_mu_z"] = masked["mean"]
        outputs["masked_prior_logvar_z"] = masked["logvar"]
        outputs["x_masked_recon"] = x_masked_recon

    if regime is not None:
        outputs["regime"] = regime
    return outputs


def compute_step_metrics(
    experiment,
    batch: dict[str, torch.Tensor],
    train: bool,
    phase,
) -> dict[str, torch.Tensor | float]:
    """Run one minibatch and return its optimization tensor and diagnostics."""

    sample_epsilon = (train and phase.sample_epsilon) or (
        not train and experiment.config.vae_sample_eval
    )
    # In Phase 5 the temporal-prior path must run even at the first warmup
    # epoch, when the physical masked-loss weight is still zero, because the
    # target-only posterior-to-prior KL remains active as a latent anchor.
    compute_masked = (
        phase.masked_reconstruction_weight > 0.0
        or phase.masked_first_difference_weight > 0.0
        or phase.masked_target_z_kl_weight > 0.0
    )
    outputs = reconstruct_batch(
        experiment,
        batch,
        sample_epsilon=sample_epsilon,
        compute_masked=compute_masked,
    )

    losses = icm_state_space_vae_loss(
        x=outputs["x"],
        x_recon=outputs["x_recon"],
        mu_epsilon=outputs["mu_epsilon"],
        logvar_epsilon=outputs["logvar_epsilon"],
        mu_z=outputs["mu_z"],
        logvar_z=outputs["logvar_z"],
        prior_mu_z=outputs["prior_mu_z"],
        prior_logvar_z=outputs["prior_logvar_z"],
        reconstruction_weight=phase.reconstruction_weight,
        z_kl_beta=phase.z_kl_beta,
        epsilon_kl_beta=phase.epsilon_kl_beta,
        free_bits_nats=experiment.config.free_bits_nats,
    )
    # Full-path components remain available as diagnostics in every phase. In
    # masked-target fine-tuning their scheduler weights are all zero, so none of
    # them contributes to the optimization objective or parameter gradients.
    total_loss = losses.loss

    masked_loss = None
    masked_first_difference_loss = None
    masked_target_z_kl = None
    if compute_masked:
        masked_loss = masked_reconstruction_mse(
            x=outputs["x"],
            x_masked_recon=outputs["x_masked_recon"],
            channel_indices=experiment.masked_reconstruction_channel_indices,
            skip_initial_window=(
                experiment.config.masked_reconstruction_skip_initial_window
            ),
        )
        total_loss = total_loss + phase.masked_reconstruction_weight * masked_loss
        masked_first_difference_loss = masked_first_difference_mse(
            x=outputs["x"],
            x_masked_recon=outputs["x_masked_recon"],
            channel_indices=experiment.masked_reconstruction_channel_indices,
            skip_initial_window=(
                experiment.config.masked_reconstruction_skip_initial_window
            ),
        )
        total_loss = (
            total_loss
            + phase.masked_first_difference_weight * masked_first_difference_loss
        )

    if phase.masked_target_z_kl_weight > 0.0:
        target_node_indices = tuple(
            experiment.temporal_prior.observed_node_index[node_name]
            for node_name in experiment.masked_reconstruction_node_names
        )
        masked_target_z_kl = masked_target_dynamic_kl(
            posterior_mean=outputs["mu_z"],
            posterior_logvar=outputs["logvar_z"],
            prior_mean=outputs["masked_prior_mu_z"],
            prior_logvar=outputs["masked_prior_logvar_z"],
            target_node_indices=target_node_indices,
            skip_initial_window=(
                experiment.config.masked_reconstruction_skip_initial_window
            ),
        )
        total_loss = (
            total_loss
            + phase.masked_target_z_kl_weight * masked_target_z_kl
        )

    metrics: dict[str, torch.Tensor | float] = {
        "loss_tensor": total_loss,
        "loss": float(total_loss.detach().cpu()),
        "recon_loss": float(losses.recon_loss.detach().cpu()),
        "z_kl": float(losses.z_kl.detach().cpu()),
        "epsilon_kl": float(losses.epsilon_kl.detach().cpu()),
        "z_kl_beta": float(phase.z_kl_beta),
        "epsilon_kl_beta": float(phase.epsilon_kl_beta),
    }
    if masked_loss is not None:
        metrics["masked_recon_loss"] = float(masked_loss.detach().cpu())
    if masked_first_difference_loss is not None:
        metrics["masked_first_difference_loss"] = float(
            masked_first_difference_loss.detach().cpu()
        )
    if masked_target_z_kl is not None:
        metrics["masked_target_z_kl"] = float(masked_target_z_kl.detach().cpu())
    return metrics
