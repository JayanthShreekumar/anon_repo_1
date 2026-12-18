"""Proper scoring rules for probabilistic masked reconstruction.

These functions are evaluation metrics. They are deliberately separate from
the VAE training losses. Validation and test decode samples from the learned
graph-temporal prior and assess the resulting predictive distribution with CRPS.
"""

from __future__ import annotations

import torch


def sample_crps(samples: torch.Tensor, observation: torch.Tensor) -> torch.Tensor:
    """Return empirical CRPS at every non-sample tensor position.

    ``samples`` must have shape ``[S, ...]`` and ``observation`` must have shape
    ``[...]``. For an empirical predictive distribution with draws X_1,...,X_S,
    CRPS is

        mean_s |X_s - y| - 0.5 * mean_{s,t} |X_s - X_t|.

    The second term is evaluated with an equivalent sorted-sample identity,
    avoiding an ``S x S`` pairwise tensor. This matters when evaluation uses
    100 or more masked reconstruction samples for many time points.

    With ``S=1``, the second term is zero and CRPS reduces to absolute error.
    Multiple samples are therefore required for CRPS to assess uncertainty.

    In masked EGT evaluation the concrete shapes are normally:

        samples:     [S, B, target_channels, window_samples]
        observation:    [B, target_channels, window_samples]
        return:          [B, target_channels, window_samples]

    No reduction over batch, channel, or time is performed here. Keeping those
    dimensions lets calibration select only the newly arrived temporal tail and
    retains one CRPS value per physical sample.
    """

    if samples.ndim < 1:
        raise ValueError("samples must have a leading sample dimension")
    if samples.shape[0] < 1:
        raise ValueError("samples must contain at least one draw")
    if samples.shape[1:] != observation.shape:
        raise ValueError(
            "observation must match samples after the sample dimension. "
            f"Got samples={tuple(samples.shape)} and observation={tuple(observation.shape)}."
        )
    if not samples.is_floating_point() or not observation.is_floating_point():
        raise TypeError("samples and observation must be floating-point tensors")

    # E|X-y|: average distance from every predictive draw to the observation.
    observation_term = (samples - observation.unsqueeze(0)).abs().mean(dim=0)

    # For sorted x_(1) <= ... <= x_(S),
    #
    #   0.5 * mean_{s,t}|x_s-x_t|
    #       = sum_s (2s-S-1) x_(s) / S^2,
    #
    # where the displayed index s is one-based. The zero-based coefficient used
    # below is therefore 2*s - S + 1.
    sorted_samples = samples.sort(dim=0).values
    sample_count = samples.shape[0]
    coefficient_shape = (sample_count,) + (1,) * observation.ndim
    coefficients = (
        2 * torch.arange(sample_count, device=samples.device, dtype=samples.dtype)
        - sample_count
        + 1
    ).reshape(coefficient_shape)
    spread_term = (coefficients * sorted_samples).sum(dim=0) / (sample_count ** 2)
    return observation_term - spread_term
