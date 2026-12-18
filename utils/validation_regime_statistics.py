#!/usr/bin/env python3
"""Compute validation-derived, per-regime sensor corruption scales.

Statistics are estimated from resampled physical samples, before windowing, so
each validation sample contributes exactly once.  The resulting JSON is meant
to be reused by test-time anomaly simulations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import torch

from data.wr_state_space_dataset import (
    ID_TO_REGIME,
    REGIME_TO_ID,
    assign_regimes,
    load_graph_channels,
    read_and_resample_log,
    split_name,
)
from utils.checkpointing import load_checkpoint_config


DEFAULT_OUTPUT = Path("outputs/val_based/regime_channel_statistics.json")


def compute_regime_channel_statistics(
    values: np.ndarray,
    regime_ids: np.ndarray,
    channels: Sequence[str],
    *,
    multiplier: float = 2.0,
) -> dict[str, dict]:
    """Return population statistics for every regime and sensor channel."""

    samples = np.asarray(values, dtype=np.float64)
    regimes = np.asarray(regime_ids, dtype=np.int64)
    channel_names = tuple(channels)
    if samples.ndim != 2:
        raise ValueError("values must have shape [samples, channels]")
    if regimes.shape != (samples.shape[0],):
        raise ValueError("regime_ids must have one entry per sample")
    if samples.shape[1] != len(channel_names):
        raise ValueError("channels must match the second dimension of values")
    if len(set(channel_names)) != len(channel_names):
        raise ValueError("channels must be unique")
    if not np.isfinite(samples).all():
        raise ValueError("values must contain only finite samples")
    if not np.isfinite(multiplier) or multiplier <= 0.0:
        raise ValueError("multiplier must be finite and > 0")

    result: dict[str, dict] = {}
    for regime_id in sorted(ID_TO_REGIME):
        regime_name = ID_TO_REGIME[regime_id]
        selected = samples[regimes == regime_id]
        if selected.shape[0] == 0:
            raise ValueError(f"No samples were assigned to regime {regime_name!r}")

        mean = selected.mean(axis=0)
        std = selected.std(axis=0, ddof=0)
        result[regime_name] = {
            "regime_id": int(regime_id),
            "sample_count": int(selected.shape[0]),
            "channels": {
                channel: {
                    "mean": float(mean[index]),
                    "std": float(std[index]),
                    "scaled_std": float(multiplier * std[index]),
                }
                for index, channel in enumerate(channel_names)
            },
        }
    return result


def collect_split_samples(
    *,
    data_dir: Path,
    boundaries_csv: Path,
    split: str,
    sample_rate_hz: float,
    channels: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load and concatenate one split using the training data pipeline."""

    boundaries = pd.read_csv(boundaries_csv).set_index("run_id")
    if boundaries.index.has_duplicates:
        duplicates = sorted(boundaries.index[boundaries.index.duplicated()].unique())
        raise ValueError(f"Boundary CSV has duplicate run_id values: {duplicates}")

    sample_blocks: list[np.ndarray] = []
    regime_blocks: list[np.ndarray] = []
    run_ids: list[str] = []
    for path in sorted(data_dir.rglob("*.txt")):
        if split_name(path, data_dir) != split:
            continue
        run_id = path.stem
        if run_id not in boundaries.index:
            raise ValueError(f"No boundary row found for run {run_id!r}")
        elapsed_sec, samples = read_and_resample_log(
            path=path,
            sample_rate_hz=sample_rate_hz,
            channels=channels,
        )
        sample_blocks.append(samples)
        regime_blocks.append(assign_regimes(elapsed_sec, boundaries.loc[run_id]))
        run_ids.append(run_id)

    if not sample_blocks:
        raise RuntimeError(
            f"No telemetry files found for split={split!r} in {data_dir}"
        )
    return (
        np.concatenate(sample_blocks, axis=0),
        np.concatenate(regime_blocks, axis=0),
        run_ids,
    )


def build_statistics_artifact(
    checkpoint_path: str | Path,
    *,
    config_path: str | Path | None = None,
    split: str = "val",
    multiplier: float = 2.0,
) -> dict:
    """Compute statistics using the checkpoint's verified training configuration."""

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = load_checkpoint_config(checkpoint, config_path)
    channels = load_graph_channels(config.graph_path)
    values, regime_ids, run_ids = collect_split_samples(
        data_dir=config.data_dir,
        boundaries_csv=config.boundaries_csv,
        split=split,
        sample_rate_hz=config.sample_rate_hz,
        channels=channels,
    )
    return {
        "schema_version": 1,
        "source": {
            "split": split,
            "config": str(config.graph_path),
            "checkpoint": str(Path(checkpoint_path).resolve()),
            "data_dir": str(config.data_dir),
            "boundaries_csv": str(config.boundaries_csv),
            "sample_rate_hz": float(config.sample_rate_hz),
            "run_ids": run_ids,
        },
        "estimator": {
            "standard_deviation": "population",
            "ddof": 0,
            "multiplier": float(multiplier),
            "scaled_std_definition": "multiplier * std",
        },
        "channel_order": channels,
        "regime_order": [ID_TO_REGIME[index] for index in sorted(ID_TO_REGIME)],
        "regimes": compute_regime_channel_statistics(
            values,
            regime_ids,
            channels,
            multiplier=multiplier,
        ),
    }


def save_statistics(path: str | Path, artifact: dict) -> Path:
    """Persist a statistics artifact as human-readable JSON."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(artifact, handle, indent=2)
        handle.write("\n")
    return output_path


def load_scaled_std(
    path: str | Path,
    channels: Iterable[str],
) -> np.ndarray:
    """Load ``scaled_std`` as [regime, channel] in canonical regime order."""

    with Path(path).open("r", encoding="utf-8") as handle:
        artifact = json.load(handle)
    channel_names = tuple(channels)
    stored_channels = tuple(artifact["channel_order"])
    missing = [channel for channel in channel_names if channel not in stored_channels]
    if missing:
        raise ValueError(f"Statistics artifact is missing channels: {missing}")

    return np.asarray(
        [
            [
                artifact["regimes"][ID_TO_REGIME[regime_id]]["channels"][channel][
                    "scaled_std"
                ]
                for channel in channel_names
            ]
            for regime_id in sorted(REGIME_TO_ID.values())
        ],
        dtype=np.float32,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute per-regime channel scales from clean validation telemetry."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--split", default="val")
    parser.add_argument("--multiplier", type=float, default=2.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact = build_statistics_artifact(
        args.checkpoint,
        config_path=args.config,
        split=args.split,
        multiplier=args.multiplier,
    )
    output_path = save_statistics(args.output, artifact)
    total_samples = sum(
        regime["sample_count"] for regime in artifact["regimes"].values()
    )
    print(
        f"Saved {len(artifact['channel_order'])} channels across "
        f"{len(artifact['regime_order'])} regimes ({total_samples} samples) "
        f"to {output_path}"
    )


if __name__ == "__main__":
    main()
