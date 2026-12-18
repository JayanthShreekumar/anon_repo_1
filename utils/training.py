"""Small reusable helpers for experiment training scripts."""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from utils.curriculum import CurriculumPhase


class MetricAccumulator:
    """Weighted running mean for scalar metrics."""

    def __init__(self) -> None:
        self.total_weight = 0
        self.sums: dict[str, float] = {}

    def update(self, metrics: dict[str, float], weight: int) -> None:
        self.total_weight += weight
        for key, value in metrics.items():
            self.sums[key] = self.sums.get(key, 0.0) + float(value) * weight

    def mean(self) -> dict[str, float]:
        if self.total_weight == 0:
            return {key: float("nan") for key in self.sums}
        return {key: value / self.total_weight for key, value in self.sums.items()}


def table(mapping: dict[str, Any], key: str) -> dict[str, Any]:
    value = mapping.get(key, {})
    if not isinstance(value, dict):
        raise ValueError(f"[{key}] must be a TOML table")
    return value


def nonnegative_int(mapping: dict[str, Any], key: str) -> int:
    value = int(mapping.get(key, 0))
    if value < 0:
        raise ValueError(f"curriculum.{key} must be >= 0")
    return value


def choose_device(requested: str) -> torch.device:
    requested = requested.strip().lower()
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        device = torch.device(requested)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(
            f"Invalid device {requested!r}; use auto, cpu, cuda, or cuda:<index>."
        ) from exc

    if device.type != "cuda":
        return device
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA device {requested!r} was requested, but CUDA is not available."
        )

    device_count = torch.cuda.device_count()
    if device.index is not None and device.index >= device_count:
        raise ValueError(
            f"CUDA device index {device.index} is unavailable; PyTorch sees "
            f"{device_count} GPU(s), indexed from 0 to {device_count - 1}."
        )
    return device


def set_seed(seed: int, deterministic: bool) -> None:
    # PYTHONHASHSEED only fully takes effect when set before Python starts, but
    # recording it here still makes subprocesses/workers inherit the intended
    # value and keeps the run metadata explicit.
    os.environ["PYTHONHASHSEED"] = str(seed)

    # Required by PyTorch for deterministic CUDA matmul kernels when
    # torch.use_deterministic_algorithms(True) is active.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(deterministic)


def seed_worker(worker_id: int) -> None:
    """Seed NumPy/Python RNGs inside each DataLoader worker."""

    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_run_dir(output_dir: Path, run_name: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = output_dir / f"{run_name}_{timestamp}"
    if not base.exists():
        return base
    suffix = 1
    while True:
        candidate = output_dir / f"{run_name}_{timestamp}_{suffix}"
        if not candidate.exists():
            return candidate
        suffix += 1


def tensorless_metrics(metrics: dict[str, torch.Tensor | float]) -> dict[str, float]:
    return {key: float(value) for key, value in metrics.items() if key != "loss_tensor"}


def configure_wandb_local_dirs(run_dir: Path) -> None:
    """Keep W&B local staging/cache files inside the scratch run directory."""

    base_dir = run_dir / "wandb_local"
    env_paths = {
        "WANDB_DATA_DIR": base_dir / "data",
        "WANDB_CACHE_DIR": base_dir / "cache",
        "WANDB_CONFIG_DIR": base_dir / "config",
        "WANDB_ARTIFACT_DIR": base_dir / "artifacts",
    }
    for env_name, default_path in env_paths.items():
        path = Path(os.environ.get(env_name, default_path))
        path.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(env_name, str(path))


def parameter_count_metrics(
    encoder: nn.Module,
    affine_scm_flow: nn.Module,
    temporal_prior: nn.Module,
    decoder: nn.Module,
) -> dict[str, int]:
    """Return top-level scalar parameter-count metrics for one run."""

    encoder_count = count_parameters(encoder)
    affine_scm_flow_count = count_parameters(affine_scm_flow)
    temporal_prior_count = count_parameters(temporal_prior)
    decoder_count = count_parameters(decoder)
    total_count = (
        encoder_count + affine_scm_flow_count + temporal_prior_count + decoder_count
    )
    return {
        "parameter_count_total": total_count,
        "parameter_count_trainable": count_parameters(
            encoder,
            trainable_only=True,
        )
        + count_parameters(affine_scm_flow, trainable_only=True)
        + count_parameters(temporal_prior, trainable_only=True)
        + count_parameters(decoder, trainable_only=True),
        "parameter_count_encoder": encoder_count,
        "parameter_count_affine_scm_flow": affine_scm_flow_count,
        "parameter_count_temporal_prior": temporal_prior_count,
        "parameter_count_decoder": decoder_count,
    }


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    """Count PyTorch module parameters."""

    return sum(
        parameter.numel()
        for parameter in module.parameters()
        if not trainable_only or parameter.requires_grad
    )


def set_module_trainable(module: nn.Module, trainable: bool) -> None:
    """Enable or disable gradients for every parameter in one module."""

    for parameter in module.parameters():
        parameter.requires_grad_(trainable)


def evenly_spaced_dataset_indices(length: int, count: int) -> list[int]:
    """Choose deterministic dataset indices spread across a split."""

    if length < 1:
        return []
    count = min(int(count), int(length))
    if count < 1:
        return []
    if count >= length:
        return list(range(length))
    return np.linspace(0, length - 1, count, dtype=int).tolist()


def collate_reconstruction_items(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack a small list of dataset items into a plotting batch."""

    if not items:
        raise StopIteration
    batch: dict[str, Any] = {}
    for key in items[0]:
        values = [item[key] for item in items]
        if isinstance(values[0], torch.Tensor):
            batch[key] = torch.stack(values, dim=0)
        else:
            batch[key] = values
    return batch


def normalize_text_list(values: Any, length: int) -> list[str]:
    """Return one text value per plotted chunk."""

    if values is None:
        return ["" for _ in range(length)]
    if isinstance(values, torch.Tensor):
        raw_values = values.detach().cpu().tolist()
    elif isinstance(values, str):
        raw_values = [values]
    else:
        raw_values = list(values)
    text = [str(value) for value in raw_values[:length]]
    if len(text) < length:
        text.extend("" for _ in range(length - len(text)))
    return text


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def config_to_jsonable(config: Any) -> dict[str, Any]:
    raw = asdict(config)
    for key, value in list(raw.items()):
        if isinstance(value, Path):
            raw[key] = str(value)
        elif isinstance(value, tuple):
            raw[key] = list(value)
    return raw


def format_epoch(
    epoch: int,
    train_metrics: dict[str, float],
    val_metrics: dict[str, float],
    phase: CurriculumPhase,
) -> str:
    text = (
        f"epoch {epoch} [{phase.name} {phase.epoch_in_phase}/{phase.phase_epochs}]: "
        f"train_loss={train_metrics['loss']:.6f} "
        f"train_recon={train_metrics['recon_loss']:.6f}"
    )
    if train_metrics.get("z_kl_beta", 0.0) > 0.0:
        text += (
            f" train_z_kl={train_metrics['z_kl']:.6f}"
            f" z_beta={train_metrics['z_kl_beta']:.6f}"
        )
    if train_metrics.get("epsilon_kl_beta", 0.0) > 0.0:
        text += (
            f" train_epsilon_kl={train_metrics['epsilon_kl']:.6f}"
            f" epsilon_beta={train_metrics['epsilon_kl_beta']:.6f}"
        )
    if "masked_recon_loss" in train_metrics:
        text += f" train_masked_recon={train_metrics['masked_recon_loss']:.6f}"
    if "masked_first_difference_loss" in train_metrics:
        text += (
            " train_masked_first_difference="
            f"{train_metrics['masked_first_difference_loss']:.6f}"
        )
    if "masked_target_z_kl" in train_metrics:
        text += (
            f" train_masked_target_z_kl="
            f"{train_metrics['masked_target_z_kl']:.6f}"
        )
    if val_metrics:
        text += (
            f" val_loss={val_metrics['loss']:.6f}"
            f" val_recon={val_metrics['recon_loss']:.6f}"
        )
        if val_metrics.get("z_kl_beta", 0.0) > 0.0:
            text += f" val_z_kl={val_metrics['z_kl']:.6f}"
        if val_metrics.get("epsilon_kl_beta", 0.0) > 0.0:
            text += f" val_epsilon_kl={val_metrics['epsilon_kl']:.6f}"
        if "masked_recon_loss" in val_metrics:
            text += f" val_masked_recon={val_metrics['masked_recon_loss']:.6f}"
        if "masked_first_difference_loss" in val_metrics:
            text += (
                " val_masked_first_difference="
                f"{val_metrics['masked_first_difference_loss']:.6f}"
            )
        if "masked_target_z_kl" in val_metrics:
            text += (
                f" val_masked_target_z_kl="
                f"{val_metrics['masked_target_z_kl']:.6f}"
            )
    return text


def format_phase_start(epoch: int, phase: CurriculumPhase) -> str:
    return (
        f"Starting phase {phase.name} at epoch {epoch}: "
        f"epochs={phase.phase_epochs}, "
        f"train_encoder={phase.train_encoder}, "
        f"train_scm={phase.train_affine_scm_flow}, "
        f"train_prior={phase.train_temporal_prior}, "
        "target_transitions_only="
        f"{phase.train_masked_target_transitions_only}, "
        f"train_decoder={phase.train_decoder}, "
        f"z_kl_beta={phase.z_kl_beta:.6f}, "
        f"epsilon_kl_beta={phase.epsilon_kl_beta:.6f}, "
        f"masked_weight={phase.masked_reconstruction_weight:.6f}, "
        "masked_first_difference_weight="
        f"{phase.masked_first_difference_weight:.6f}, "
        f"masked_target_z_kl_weight="
        f"{phase.masked_target_z_kl_weight:.6f}"
    )


def format_batch(
    epoch: int,
    split: str,
    batch_idx: int,
    n_batches: int,
    metrics: dict[str, float],
    phase: CurriculumPhase,
) -> str:
    text = (
        f"epoch {epoch} [{phase.name}] {split} batch {batch_idx}/{n_batches}: "
        f"loss={metrics['loss']:.6f} "
        f"recon={metrics['recon_loss']:.6f}"
    )
    if metrics.get("z_kl_beta", 0.0) > 0.0:
        text += f" z_kl={metrics['z_kl']:.6f}"
    if metrics.get("epsilon_kl_beta", 0.0) > 0.0:
        text += f" epsilon_kl={metrics['epsilon_kl']:.6f}"
    if "masked_recon_loss" in metrics:
        text += f" masked_recon={metrics['masked_recon_loss']:.6f}"
    if "masked_first_difference_loss" in metrics:
        text += (
            " masked_first_difference="
            f"{metrics['masked_first_difference_loss']:.6f}"
        )
    if "masked_target_z_kl" in metrics:
        text += f" masked_target_z_kl={metrics['masked_target_z_kl']:.6f}"
    return text
