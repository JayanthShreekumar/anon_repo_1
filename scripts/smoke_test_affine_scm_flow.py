#!/usr/bin/env python3
"""Smoke test one direct-noise state-space ICM-VAE training batch."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.wr_state_space_dataset import make_wr_dataloaders
from losses import icm_state_space_vae_loss
from models import load_node_specs
from utils.wr_scm_flow_config import load_experiment_config
from utils.wr_scm_flow_setup import create_model_modules


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", type=Path, default=Path("configs/wr_engine_graph.toml"))
    parser.add_argument("--batch-size", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_experiment_config(args.graph)
    loaders = make_wr_dataloaders(
        data_dir=config.data_dir,
        boundaries_csv=config.boundaries_csv,
        splits=(config.train_split,),
        train_split=config.train_split,
        batch_size=args.batch_size,
        graph_config=config.graph_path,
        sample_rate_hz=config.sample_rate_hz,
        window_seconds=config.window_seconds,
        stride_seconds=config.stride_seconds,
        chunk_length=config.chunk_length,
        regular_chunk_stride=config.regular_chunk_stride,
        transition_chunk_stride=config.transition_chunk_stride,
        normalize=config.normalize,
    )
    dataset = loaders[config.train_split].dataset
    batch = next(iter(loaders[config.train_split]))
    x = batch["x"]
    regime = batch["regime"] if config.scm_condition_on_regime else None
    center_sec = (
        batch["center_sec"]
        if config.temporal_prior_condition_on_elapsed_time
        else None
    )
    node_specs = load_node_specs(config.graph_path, dataset.channels)

    encoder, flow, prior, decoder = create_model_modules(
        config=config,
        node_specs=node_specs,
        n_channels=len(dataset.channels),
        window_samples=dataset.window_samples,
        num_regimes=len(dataset.regime_to_id),
        device=torch.device("cpu"),
    )

    posterior = encoder(x)
    mu_epsilon = posterior["mu_epsilon"]
    logvar_epsilon = posterior["logvar_epsilon"]
    structural = flow.forward_from_epsilon(mu_epsilon, regime=regime)
    z = structural["z"]
    mu_z = structural["loc"] + structural["scale"] * mu_epsilon
    logvar_z = logvar_epsilon + 2.0 * torch.log(structural["scale"])
    prior_params = prior(z, regime=regime, center_sec=center_sec)
    x_recon = decoder(z)["x_recon"]

    losses = icm_state_space_vae_loss(
        x=x,
        x_recon=x_recon,
        mu_epsilon=mu_epsilon,
        logvar_epsilon=logvar_epsilon,
        mu_z=mu_z,
        logvar_z=logvar_z,
        prior_mu_z=prior_params["mean"],
        prior_logvar_z=prior_params["logvar"],
        reconstruction_weight=1.0,
        z_kl_beta=1e-3,
        epsilon_kl_beta=1e-3,
    )
    losses.loss.backward()

    inverse = flow.inverse(z, regime=regime)
    cycle = flow.forward_from_epsilon(inverse["epsilon"], regime=regime)["z"]
    masked = prior.masked_states(
        z_observed=z,
        target_node_names=config.masked_reconstruction_nodes,
        regime=regime,
        center_sec=center_sec,
    )
    x_masked = decoder(masked["z"])["x_recon"]

    print(f"x: {tuple(x.shape)}")
    print(f"mu_epsilon: {tuple(mu_epsilon.shape)}")
    print(f"z: {tuple(z.shape)}")
    print(f"x_recon: {tuple(x_recon.shape)}")
    print(f"x_masked_recon: {tuple(x_masked.shape)}")
    print(f"loss: {float(losses.loss.detach()):.6f}")
    print(f"z_kl: {float(losses.z_kl.detach()):.6f}")
    print(f"epsilon_kl: {float(losses.epsilon_kl.detach()):.6f}")
    print(f"inverse_forward_max_error: {(cycle - z).abs().max().item():.6e}")
    print("backward: passed")


if __name__ == "__main__":
    main()
