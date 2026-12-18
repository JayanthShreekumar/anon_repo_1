"""Checkpoint and history-file helpers for WR SCM-flow experiments."""

from __future__ import annotations

import csv
from dataclasses import asdict
from pathlib import Path
from typing import Mapping

import torch

from main import load_toml_config
from utils.training import config_to_jsonable
from utils.wr_scm_flow_config import WRSCMFlowConfig, load_experiment_config


def load_checkpoint_config(
    checkpoint: Mapping, config_path: str | Path | None = None
) -> WRSCMFlowConfig:
    """Load the checkpoint's complete training TOML and reject any mismatch."""

    assert "graph_config" in checkpoint, "Checkpoint lacks its recorded graph configuration"
    saved = checkpoint["config"]
    path = Path(saved["graph_path"] if config_path is None else config_path).resolve()
    raw = load_toml_config(path)
    config = load_experiment_config(path, raw_config=raw)
    actual = config_to_jsonable(config)
    actual["graph_path"] = saved["graph_path"]
    assert actual.keys() == saved.keys(), "Checkpoint configuration schema differs from training TOML"
    mismatches = [key for key in actual if actual[key] != saved[key]]
    assert not mismatches, f"Checkpoint configuration mismatch: {', '.join(mismatches)}"
    assert raw == checkpoint["graph_config"], "Checkpoint graph/TOML contents differ from training"
    return config


def save_checkpoint(
    experiment,
    filename: str,
    epoch: int,
    metrics: dict[str, float],
) -> None:
    """Save model, optimizer, config, and curriculum phase state."""

    experiment.require_ready()
    assert experiment.encoder is not None
    assert experiment.affine_scm_flow is not None
    assert experiment.temporal_prior is not None
    assert experiment.decoder is not None
    assert experiment.optimizer is not None
    assert load_toml_config(experiment.config.graph_path) == experiment.raw_config, "Training TOML changed during the run"

    phase = experiment.curriculum_phase(epoch)
    torch.save(
        {
            "epoch": epoch,
            "curriculum_phase": asdict(phase),
            "metrics": metrics,
            "config": config_to_jsonable(experiment.config),
            "graph_config": experiment.raw_config,
            "encoder": experiment.encoder.state_dict(),
            "affine_scm_flow": experiment.affine_scm_flow.state_dict(),
            "temporal_prior": experiment.temporal_prior.state_dict(),
            "decoder": experiment.decoder.state_dict(),
            "optimizer": experiment.optimizer.state_dict(),
        },
        experiment.run_dir / filename,
    )


def load_checkpoint(experiment, path: Path) -> None:
    """Load model and optimizer state into an already constructed experiment."""

    experiment.require_ready()
    assert experiment.encoder is not None
    assert experiment.affine_scm_flow is not None
    assert experiment.temporal_prior is not None
    assert experiment.decoder is not None
    assert experiment.optimizer is not None

    checkpoint = torch.load(path, map_location=experiment.device, weights_only=True)
    config = load_checkpoint_config(checkpoint, experiment.config.graph_path)
    assert config == experiment.config, "Checkpoint differs from the active experiment configuration"
    experiment.encoder.load_state_dict(checkpoint["encoder"])
    experiment.affine_scm_flow.load_state_dict(checkpoint["affine_scm_flow"])
    experiment.temporal_prior.load_state_dict(checkpoint["temporal_prior"])
    experiment.decoder.load_state_dict(checkpoint["decoder"])
    experiment.optimizer.load_state_dict(checkpoint["optimizer"])


def append_history(
    experiment,
    epoch: int,
    split: str,
    metrics: dict[str, float],
) -> None:
    """Append one row while keeping a valid CSV schema across all phases.

    Some metrics, such as masked reconstruction loss, appear only in later
    curriculum phases. If a new metric appears, expand the existing header and
    rewrite earlier rows with blank values before appending the new row.
    """

    path = experiment.run_dir / "history.csv"
    phase = experiment.curriculum_phase(epoch)
    row = {
        "epoch": epoch,
        "split": split,
        "curriculum_phase": phase.name,
        "curriculum_phase_epoch": phase.epoch_in_phase,
        "curriculum_phase_epochs": phase.phase_epochs,
        **metrics,
    }
    if not path.exists():
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        return

    with path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or ())
        new_fields = [name for name in row if name not in fieldnames]
        old_rows = list(reader) if new_fields else []

    if new_fields:
        fieldnames.extend(new_fields)
        temporary_path = path.with_name(f".{path.name}.tmp")
        with temporary_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(old_rows)
        temporary_path.replace(path)

    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writerow(row)
