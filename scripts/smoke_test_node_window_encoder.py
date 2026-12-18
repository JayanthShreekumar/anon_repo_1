#!/usr/bin/env python3
"""Smoke test the node-local exogenous-noise encoder."""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.wr_state_space_dataset import load_state_space_defaults, make_wr_dataloaders
from models import NodeWindowEncoder, load_node_specs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test node-window encoder/decoder.")
    parser.add_argument("--graph", type=Path, default=Path("configs/wr_engine_graph.toml"))
    parser.add_argument("--data-dir", type=Path, default=Path("datasets/wr_data"))
    parser.add_argument(
        "--boundaries-csv",
        type=Path,
        default=Path("outputs/manual_regimes/manual_regime_boundaries.csv"),
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    defaults = load_state_space_defaults(args.graph)
    loaders = make_wr_dataloaders(
        data_dir=args.data_dir,
        boundaries_csv=args.boundaries_csv,
        batch_size=args.batch_size,
        graph_config=args.graph,
        sample_rate_hz=defaults["sample_rate_hz"],
        window_seconds=defaults["window_seconds"],
        stride_seconds=defaults["stride_seconds"],
        chunk_length=defaults["chunk_length"],
        regular_chunk_stride=defaults["regular_chunk_stride"],
        transition_chunk_stride=defaults["transition_chunk_stride"],
    )
    dataset = loaders["train"].dataset
    batch = next(iter(loaders["train"]))
    x = batch["x"]

    node_specs = load_node_specs(args.graph, dataset.channels)
    model_cfg = load_model_config(args.graph)
    latent_dim = int(model_cfg.get("latent_dim", 0))
    if latent_dim < 1:
        raise ValueError("model.latent_dim must be >= 1")
    encoder_cfg = model_cfg.get("encoder", {})
    hidden_dim = (
        args.hidden_dim
        if args.hidden_dim is not None
        else int(model_cfg.get("hidden_dim", 64))
    )
    encoder = NodeWindowEncoder(
        node_specs=node_specs,
        window_samples=dataset.window_samples,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        num_hidden_layers=int(encoder_cfg.get("num_hidden_layers", 2)),
        use_node_embedding=bool(encoder_cfg.get("use_node_embedding", True)),
    )
    with torch.no_grad():
        posterior = encoder(x)
        mu_epsilon = posterior["mu_epsilon"]
        logvar_epsilon = posterior["logvar_epsilon"]

    print(f"x: {tuple(x.shape)}")
    print(f"mu_epsilon: {tuple(mu_epsilon.shape)}")
    print(f"logvar_epsilon: {tuple(logvar_epsilon.shape)}")
    print(f"latent_dim: {latent_dim}")
    for spec in node_specs:
        if not spec.is_observed:
            continue
        assert spec.observed_index is not None
        print(
            f"{spec.name}: "
            f"mu_epsilon={tuple(mu_epsilon[:, :, spec.observed_index, :].shape)}"
        )


def load_model_config(path: Path) -> dict:
    with path.open("rb") as handle:
        config = tomllib.load(handle)
    return config.get("model", {})


if __name__ == "__main__":
    main()
