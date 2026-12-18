"""Losses for the direct-noise state-space ICM-VAE."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class ICMStateSpaceVAELoss:
    """Scalar components of the regularized negative dynamic ELBO."""

    loss: torch.Tensor
    recon_loss: torch.Tensor
    z_kl: torch.Tensor
    z_kl_raw: torch.Tensor
    epsilon_kl: torch.Tensor
    epsilon_kl_raw: torch.Tensor


def reparameterize_gaussian(
    mean: torch.Tensor,
    logvar: torch.Tensor,
    sample: bool,
) -> torch.Tensor:
    """Draw a differentiable diagonal-Gaussian sample, or return its mean."""

    if mean.shape != logvar.shape:
        raise ValueError("mean and logvar must have the same shape")
    if not sample:
        return mean
    return mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)


def diagonal_gaussian_kl(
    mean_q: torch.Tensor,
    logvar_q: torch.Tensor,
    mean_p: torch.Tensor,
    logvar_p: torch.Tensor,
) -> torch.Tensor:
    """Return KL(q || p), summed over the final latent dimension."""

    if not (
        mean_q.shape == logvar_q.shape == mean_p.shape == logvar_p.shape
    ):
        raise ValueError("all Gaussian parameter tensors must have the same shape")
    variance_ratio = torch.exp(logvar_q - logvar_p)
    mean_distance = (mean_q - mean_p).square() * torch.exp(-logvar_p)
    return 0.5 * (
        logvar_p - logvar_q + variance_ratio + mean_distance - 1.0
    ).sum(dim=-1)


def icm_state_space_vae_loss(
    *,
    x: torch.Tensor,
    x_recon: torch.Tensor,
    mu_epsilon: torch.Tensor,
    logvar_epsilon: torch.Tensor,
    mu_z: torch.Tensor,
    logvar_z: torch.Tensor,
    prior_mu_z: torch.Tensor,
    prior_logvar_z: torch.Tensor,
    reconstruction_weight: float,
    z_kl_beta: float,
    epsilon_kl_beta: float,
    free_bits_nats: float = 0.0,
) -> ICMStateSpaceVAELoss:
    """Compute reconstruction, dynamic-z KL, and exogenous-noise KL.

    ``q(z_i,k)`` is the Gaussian induced when the affine structural mechanism
    transforms ``q(epsilon_i,k | W_i,k)`` under the sampled causal context.
    ``p(z_i,k | history, parents)`` is supplied by the separate temporal prior.
    All Gaussian tensors use the compact observed-node axis; deterministic
    latent nodes therefore have neither an epsilon KL nor a local dynamic KL.
    """

    if x.shape != x_recon.shape:
        raise ValueError("x and x_recon must have the same shape")

    recon_loss = F.mse_loss(x_recon, x)
    z_terms = diagonal_gaussian_kl(
        mu_z,
        logvar_z,
        prior_mu_z,
        prior_logvar_z,
    )
    epsilon_terms = diagonal_gaussian_kl(
        mu_epsilon,
        logvar_epsilon,
        torch.zeros_like(mu_epsilon),
        torch.zeros_like(logvar_epsilon),
    )

    z_kl_raw = z_terms.mean()
    epsilon_kl_raw = epsilon_terms.mean()
    if free_bits_nats > 0:
        minimum = float(free_bits_nats) * float(mu_epsilon.shape[-1])
        z_kl = z_terms.clamp_min(minimum).mean()
        epsilon_kl = epsilon_terms.clamp_min(minimum).mean()
    else:
        z_kl = z_kl_raw
        epsilon_kl = epsilon_kl_raw

    loss = (
        float(reconstruction_weight) * recon_loss
        + float(z_kl_beta) * z_kl
        + float(epsilon_kl_beta) * epsilon_kl
    )
    return ICMStateSpaceVAELoss(
        loss=loss,
        recon_loss=recon_loss,
        z_kl=z_kl,
        z_kl_raw=z_kl_raw,
        epsilon_kl=epsilon_kl,
        epsilon_kl_raw=epsilon_kl_raw,
    )


def masked_reconstruction_mse(
    *,
    x: torch.Tensor,
    x_masked_recon: torch.Tensor,
    channel_indices: list[int] | tuple[int, ...],
    skip_initial_window: bool = True,
) -> torch.Tensor:
    """Return MSE over the selected train-standardized channels.

    Every channel is already standardized with train-only statistics. Keeping
    the loss in those dimensionless units prevents large-unit sensors such as
    RPM from dominating smaller-unit sensors such as fuel rate.
    """

    if x_masked_recon.shape != x.shape:
        raise ValueError("x_masked_recon and x must have the same shape")
    if x.ndim != 4:
        raise ValueError("x must have shape [batch, chunk_length, channels, samples]")
    if not channel_indices:
        raise ValueError("channel_indices must not be empty")

    start = 1 if skip_initial_window else 0
    if x.shape[1] <= start:
        return x.new_zeros(())
    indices = torch.as_tensor(channel_indices, device=x.device, dtype=torch.long)
    target = x[:, start:].index_select(dim=2, index=indices)
    prediction = x_masked_recon[:, start:].index_select(dim=2, index=indices)
    return F.mse_loss(prediction, target)


def masked_first_difference_mse(
    *,
    x: torch.Tensor,
    x_masked_recon: torch.Tensor,
    channel_indices: list[int] | tuple[int, ...],
    skip_initial_window: bool = True,
) -> torch.Tensor:
    """Return MSE between adjacent masked-reconstruction sample changes."""

    if x_masked_recon.shape != x.shape:
        raise ValueError("x_masked_recon and x must have the same shape")
    if x.ndim != 4:
        raise ValueError("x must have shape [batch, chunk_length, channels, samples]")
    if not channel_indices:
        raise ValueError("channel_indices must not be empty")

    start = 1 if skip_initial_window else 0
    if x.shape[1] <= start or x.shape[-1] < 2:
        return x.new_zeros(())
    indices = torch.as_tensor(channel_indices, device=x.device, dtype=torch.long)
    target = x[:, start:].index_select(dim=2, index=indices)
    prediction = x_masked_recon[:, start:].index_select(dim=2, index=indices)
    return F.mse_loss(
        prediction[..., 1:] - prediction[..., :-1],
        target[..., 1:] - target[..., :-1],
    )


def masked_target_dynamic_kl(
    *,
    posterior_mean: torch.Tensor,
    posterior_logvar: torch.Tensor,
    prior_mean: torch.Tensor,
    prior_logvar: torch.Tensor,
    target_node_indices: list[int] | tuple[int, ...],
    skip_initial_window: bool = True,
) -> torch.Tensor:
    """Anchor a context-only target prior to the frozen observation posterior.

    Phase 5 decodes target states predicted by the temporal prior rather than
    states inferred from the current target window. The current-window
    posterior remains available during training as a detached teacher. This KL
    updates the target temporal prior while preventing it from leaving the
    latent coordinate system understood by the frozen decoder.
    """

    if not (
        posterior_mean.shape
        == posterior_logvar.shape
        == prior_mean.shape
        == prior_logvar.shape
    ):
        raise ValueError("posterior and prior tensors must have the same shape")
    if posterior_mean.ndim != 4:
        raise ValueError(
            "posterior and prior tensors must have shape "
            "[batch, chunk_length, observed_nodes, latent_dim]"
        )
    if not target_node_indices:
        raise ValueError("target_node_indices must not be empty")
    if (
        min(target_node_indices) < 0
        or max(target_node_indices) >= posterior_mean.shape[2]
    ):
        raise IndexError(
            "target_node_indices contains an out-of-range observed-node index"
        )

    start = 1 if skip_initial_window else 0
    if posterior_mean.shape[1] <= start:
        return posterior_mean.new_zeros(())

    indices = torch.as_tensor(
        target_node_indices,
        device=posterior_mean.device,
        dtype=torch.long,
    )
    # Detaching both posterior parameters makes the KL one-way distillation:
    # only the context-only temporal prior is allowed to move toward q(z|x).
    mean_q = posterior_mean[:, start:].index_select(2, indices).detach()
    logvar_q = posterior_logvar[:, start:].index_select(2, indices).detach()
    mean_p = prior_mean[:, start:].index_select(2, indices)
    logvar_p = prior_logvar[:, start:].index_select(2, indices)
    return diagonal_gaussian_kl(mean_q, logvar_q, mean_p, logvar_p).mean()
