"""Matplotlib reconstruction plots for W&B."""

from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import matplotlib

matplotlib.use("Agg")

import numpy as np
import torch
from matplotlib import pyplot as plt
from matplotlib.figure import Figure


def reconstruction_window_figure(
    original: torch.Tensor,
    reconstructed: torch.Tensor,
    channel_index: int,
    channel_name: str,
    sample_rate_hz: float,
    split: str,
    epoch: int,
    run_ids,
    center_sec: torch.Tensor | None = None,
    channel_mean: float | None = None,
    channel_std: float | None = None,
    max_chunks: int = 4,
    max_windows: int = 4,
    masked_reconstructed: torch.Tensor | None = None,
) -> Figure:
    """Create a static Matplotlib grid of original vs reconstructed windows."""

    if original.ndim != 4 or reconstructed.ndim != 4:
        raise ValueError("original and reconstructed must have shape [B, K, C, T]")
    if original.shape != reconstructed.shape:
        raise ValueError(
            "original and reconstructed must have the same shape. "
            f"Got {tuple(original.shape)} and {tuple(reconstructed.shape)}."
        )
    if masked_reconstructed is not None and masked_reconstructed.shape != original.shape:
        raise ValueError(
            "masked_reconstructed must match original shape. "
            f"Got {tuple(masked_reconstructed.shape)} and {tuple(original.shape)}."
        )
    if channel_index < 0 or channel_index >= original.shape[2]:
        raise ValueError(
            f"channel_index={channel_index} is outside channel axis of size {original.shape[2]}"
        )
    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be > 0")

    n_chunks = min(int(max_chunks), int(original.shape[0]))
    n_windows = min(int(max_windows), int(original.shape[1]))
    if n_chunks < 1:
        raise ValueError("max_chunks must select at least one chunk")
    if n_windows < 1:
        raise ValueError("max_windows must select at least one window")

    chunk_indices = evenly_spaced_indices(original.shape[0], n_chunks)
    window_indices = evenly_spaced_indices(original.shape[1], n_windows)
    run_id_list = normalize_run_ids(run_ids, original.shape[0])
    centers = (
        center_sec[chunk_indices].detach().cpu().numpy()
        if center_sec is not None
        else None
    )

    y_true = original[chunk_indices, :, channel_index, :].detach().cpu().numpy()
    y_recon = reconstructed[chunk_indices, :, channel_index, :].detach().cpu().numpy()
    y_masked = None
    if masked_reconstructed is not None:
        y_masked = (
            masked_reconstructed[chunk_indices, :, channel_index, :]
            .detach()
            .cpu()
            .numpy()
        )
    if channel_mean is not None and channel_std is not None:
        y_true = y_true * float(channel_std) + float(channel_mean)
        y_recon = y_recon * float(channel_std) + float(channel_mean)
        if y_masked is not None:
            y_masked = y_masked * float(channel_std) + float(channel_mean)

    time_sec = np.arange(y_true.shape[-1], dtype=np.float32) / float(sample_rate_hz)
    fig_width = max(5.0, 4.0 * n_windows)
    fig_height = max(3.0, 2.6 * n_chunks)
    fig, axes = plt.subplots(
        n_chunks,
        n_windows,
        figsize=(fig_width, fig_height),
        squeeze=False,
        sharex=True,
    )

    for chunk_idx in range(n_chunks):
        for col_idx, window_idx in enumerate(window_indices):
            ax = axes[chunk_idx, col_idx]
            ax.plot(time_sec, y_true[chunk_idx, window_idx], color="#1f77b4", linewidth=1.4)
            ax.plot(
                time_sec,
                y_recon[chunk_idx, window_idx],
                color="#d62728",
                linewidth=1.4,
                linestyle="--",
            )
            if y_masked is not None:
                ax.plot(
                    time_sec,
                    y_masked[chunk_idx, window_idx],
                    color="#2ca02c",
                    linewidth=1.3,
                    linestyle=":",
                )
            center_text = ""
            if centers is not None:
                center_text = f", center={centers[chunk_idx, window_idx]:.1f}s"
            source_chunk = chunk_indices[chunk_idx]
            ax.set_title(
                f"chunk {source_chunk}, window {window_idx}{center_text}\n"
                f"run {run_id_list[source_chunk]}",
                fontsize=9,
            )
            ax.grid(True, alpha=0.25)
            if chunk_idx == n_chunks - 1:
                ax.set_xlabel("seconds")
            if col_idx == 0:
                ax.set_ylabel(channel_name)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if not handles:
        legend_labels = ["original", "reconstructed"]
        if y_masked is not None:
            legend_labels.append("masked reconstructed")
        axes[0, 0].legend(legend_labels, loc="best", fontsize=8)
    fig.suptitle(f"{split} {channel_name} reconstruction, epoch {epoch}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def reconstruction_chunk_series_figure(
    original: torch.Tensor,
    reconstructed: torch.Tensor,
    channel_index: int,
    channel_name: str,
    sample_rate_hz: float,
    split: str,
    epoch: int,
    chunk_index: int,
    run_id: str,
    dataset_index: int,
    center_sec: torch.Tensor | None = None,
    channel_mean: float | None = None,
    channel_std: float | None = None,
    max_windows: int | None = None,
    masked_reconstructed: torch.Tensor | None = None,
) -> Figure:
    """Plot one selected chunk as a compact back-to-back window sequence."""

    if original.ndim != 4 or reconstructed.ndim != 4:
        raise ValueError("original and reconstructed must have shape [B, K, C, T]")
    if original.shape != reconstructed.shape:
        raise ValueError(
            "original and reconstructed must have the same shape. "
            f"Got {tuple(original.shape)} and {tuple(reconstructed.shape)}."
        )
    if masked_reconstructed is not None and masked_reconstructed.shape != original.shape:
        raise ValueError(
            "masked_reconstructed must match original shape. "
            f"Got {tuple(masked_reconstructed.shape)} and {tuple(original.shape)}."
        )
    if chunk_index < 0 or chunk_index >= original.shape[0]:
        raise ValueError(
            f"chunk_index={chunk_index} is outside batch axis of size {original.shape[0]}"
        )
    if channel_index < 0 or channel_index >= original.shape[2]:
        raise ValueError(
            f"channel_index={channel_index} is outside channel axis of size {original.shape[2]}"
        )
    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be > 0")

    n_windows_total = int(original.shape[1])
    if max_windows is None:
        window_indices = list(range(n_windows_total))
    else:
        n_windows = min(int(max_windows), n_windows_total)
        if n_windows < 1:
            raise ValueError("max_windows must select at least one window")
        window_indices = evenly_spaced_indices(n_windows_total, n_windows)

    y_true = (
        original[chunk_index, window_indices, channel_index, :]
        .detach()
        .cpu()
        .numpy()
    )
    y_recon = (
        reconstructed[chunk_index, window_indices, channel_index, :]
        .detach()
        .cpu()
        .numpy()
    )
    y_masked = None
    if masked_reconstructed is not None:
        y_masked = (
            masked_reconstructed[chunk_index, window_indices, channel_index, :]
            .detach()
            .cpu()
            .numpy()
        )
    if channel_mean is not None and channel_std is not None:
        y_true = y_true * float(channel_std) + float(channel_mean)
        y_recon = y_recon * float(channel_std) + float(channel_mean)
        if y_masked is not None:
            y_masked = y_masked * float(channel_std) + float(channel_mean)

    samples_per_window = y_true.shape[-1]
    y_true_flat = y_true.reshape(-1)
    y_recon_flat = y_recon.reshape(-1)
    y_masked_flat = y_masked.reshape(-1) if y_masked is not None else None
    time_sec = np.arange(y_true_flat.shape[0], dtype=np.float32) / float(sample_rate_hz)

    fig, ax = plt.subplots(1, 1, figsize=(11.0, 3.2))
    ax.plot(time_sec, y_true_flat, color="#1f77b4", linewidth=1.3, label="original")
    ax.plot(
        time_sec,
        y_recon_flat,
        color="#d62728",
        linewidth=1.3,
        linestyle="--",
        label="reconstructed",
    )
    if y_masked_flat is not None:
        ax.plot(
            time_sec,
            y_masked_flat,
            color="#2ca02c",
            linewidth=1.2,
            linestyle=":",
            label="masked reconstructed",
        )

    for boundary_idx in range(1, len(window_indices)):
        x_boundary = boundary_idx * samples_per_window / float(sample_rate_hz)
        ax.axvline(x_boundary, color="#777777", linewidth=0.6, alpha=0.35)

    center_text = ""
    if center_sec is not None:
        centers = center_sec[chunk_index, window_indices].detach().cpu().numpy()
        center_text = f", centers {centers[0]:.1f}-{centers[-1]:.1f}s"

    first_window = window_indices[0]
    last_window = window_indices[-1]
    ax.set_title(
        f"{split} {channel_name}, epoch {epoch}, dataset chunk {dataset_index}, "
        f"windows {first_window}-{last_window}{center_text}\nrun {run_id}",
        fontsize=10,
    )
    ax.set_xlabel("seconds in selected window sequence")
    ax.set_ylabel(channel_name)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig


def streaming_node_reconstruction_figure(
    file_result: dict,
    target_indices: tuple[int, ...],
    channel_names: tuple[str, ...],
    node_name: str,
    split: str,
    epoch: int,
) -> Figure:
    """Plot one node's observed and online gated-rollout reconstruction."""

    if not target_indices or len(target_indices) != len(channel_names):
        raise ValueError("target_indices and channel_names must be non-empty and align")

    time_sec = np.asarray(file_result["time_sec"], dtype=np.float64)
    actual = np.asarray(file_result["actual"], dtype=np.float64)
    median = np.asarray(file_result["median"], dtype=np.float64)
    if actual.shape != median.shape or actual.ndim != 2:
        raise ValueError("Streaming actual and median arrays must match [time,target]")
    if time_sec.shape != (actual.shape[0],):
        raise ValueError("Streaming time_sec must match the trace time dimension")
    if any(index < 0 or index >= actual.shape[1] for index in target_indices):
        raise IndexError("target index is outside the streaming trace")

    fig, axes = plt.subplots(
        len(target_indices),
        1,
        figsize=(14.0, max(3.5, 3.2 * len(target_indices))),
        squeeze=False,
        sharex=True,
    )
    axes_flat = axes[:, 0]
    initialization_samples = int(file_result["initialization_samples"])
    initialization_end = time_sec[min(initialization_samples - 1, len(time_sec) - 1)]

    for axis, target_index, channel_name in zip(
        axes_flat,
        target_indices,
        channel_names,
        strict=True,
    ):
        axis.plot(
            time_sec,
            actual[:, target_index],
            color="#17201b",
            linewidth=1.15,
            label="observed",
        )
        axis.plot(
            time_sec,
            median[:, target_index],
            color="#2e6fba",
            linewidth=1.2,
            label="masked median reconstruction",
        )
        axis.axvspan(
            time_sec[0],
            initialization_end,
            color="#777777",
            alpha=0.10,
            label="state initialization",
        )
        axis.set_ylabel(channel_name)
        axis.grid(True, alpha=0.22)
        axis.legend(loc="best", fontsize=8, ncols=3)

    axes_flat[-1].set_xlabel("seconds from start of file")
    fig.suptitle(
        f"{split} gated rollout reconstruction, epoch {epoch}\n"
        f"{file_result['file']} | node {node_name}",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def latent_diagnostic_figures(
    latents,
    regimes,
    raw_values,
    reconstruction_errors,
    run_ids,
    center_sec,
    split: str,
    epoch: int,
    node_name: str,
    raw_value_name: str,
    error_name: str,
    regime_names: dict[int, str] | None = None,
) -> dict[str, Figure]:
    """Create PCA latent-space diagnostics for one node.

    Each row in `latents` represents one node-window latent vector. The same row
    in `regimes`, `raw_values`, `reconstruction_errors`, `run_ids`, and
    `center_sec` describes that window. We first deduplicate by run/time because
    transition oversampling can place the same physical window in several
    chunks. Then one PCA basis is fit on the deduplicated latents, and all three
    plots use that same 2D coordinate system.
    """

    latents_np = to_numpy_2d(latents, "latents")
    regimes_np = to_numpy_1d(regimes, "regimes").astype(np.int64)
    raw_np = to_numpy_1d(raw_values, "raw_values")
    error_np = to_numpy_1d(reconstruction_errors, "reconstruction_errors")
    center_np = to_numpy_1d(center_sec, "center_sec")
    run_id_list = [str(value) for value in run_ids]

    n_rows = latents_np.shape[0]
    for name, values in (
        ("regimes", regimes_np),
        ("raw_values", raw_np),
        ("reconstruction_errors", error_np),
        ("center_sec", center_np),
        ("run_ids", run_id_list),
    ):
        if len(values) != n_rows:
            raise ValueError(
                f"{name} must have {n_rows} rows to match latents; got {len(values)}"
            )

    keep_idx = unique_window_indices(run_id_list, center_np)
    latents_np = latents_np[keep_idx]
    regimes_np = regimes_np[keep_idx]
    raw_np = raw_np[keep_idx]
    error_np = error_np[keep_idx]
    center_np = center_np[keep_idx]
    run_id_list = [run_id_list[int(index)] for index in keep_idx]

    finite_mask = (
        np.isfinite(latents_np).all(axis=1)
        & np.isfinite(raw_np)
        & np.isfinite(error_np)
        & np.isfinite(center_np)
    )
    latents_np = latents_np[finite_mask]
    regimes_np = regimes_np[finite_mask]
    raw_np = raw_np[finite_mask]
    error_np = error_np[finite_mask]
    center_np = center_np[finite_mask]
    if latents_np.shape[0] < 2:
        raise ValueError("Need at least two finite latent windows for PCA plots")

    coords, explained = pca_project_2d(latents_np)
    pca_suffix = (
        f"PC1 {100.0 * explained[0]:.1f}% var, "
        f"PC2 {100.0 * explained[1]:.1f}% var"
    )

    return {
        "regime": latent_regime_scatter_figure(
            coords=coords,
            regimes=regimes_np,
            split=split,
            epoch=epoch,
            node_name=node_name,
            pca_suffix=pca_suffix,
            regime_names=regime_names,
        ),
        "raw_value": latent_continuous_scatter_figure(
            coords=coords,
            values=raw_np,
            split=split,
            epoch=epoch,
            node_name=node_name,
            color_label=raw_value_name,
            title_suffix="colored by raw signal level",
            pca_suffix=pca_suffix,
            cmap="viridis",
        ),
        "reconstruction_error": latent_continuous_scatter_figure(
            coords=coords,
            values=error_np,
            split=split,
            epoch=epoch,
            node_name=node_name,
            color_label=error_name,
            title_suffix="colored by reconstruction error",
            pca_suffix=pca_suffix,
            cmap="magma",
        ),
    }


def latent_regime_scatter_figure(
    coords: np.ndarray,
    regimes: np.ndarray,
    split: str,
    epoch: int,
    node_name: str,
    pca_suffix: str,
    regime_names: dict[int, str] | None,
) -> Figure:
    """Scatter PCA latents with one color per regime id."""

    fig, ax = plt.subplots(1, 1, figsize=(7.2, 5.4))
    for regime_id in sorted(np.unique(regimes).tolist()):
        mask = regimes == regime_id
        label = str(regime_id)
        if regime_names is not None:
            label = regime_names.get(int(regime_id), label)
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=12,
            alpha=0.75,
            label=label,
            linewidths=0,
        )
    ax.set_title(f"{split} node {node_name} PCA(mu_z), epoch {epoch}\ncolored by regime")
    ax.set_xlabel(pca_suffix.split(", ")[0])
    ax.set_ylabel(pca_suffix.split(", ")[1])
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8, frameon=True)
    fig.tight_layout()
    return fig


def latent_continuous_scatter_figure(
    coords: np.ndarray,
    values: np.ndarray,
    split: str,
    epoch: int,
    node_name: str,
    color_label: str,
    title_suffix: str,
    pca_suffix: str,
    cmap: str,
) -> Figure:
    """Scatter PCA latents with a continuous diagnostic color value."""

    fig, ax = plt.subplots(1, 1, figsize=(7.2, 5.4))
    scatter = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=values,
        cmap=cmap,
        s=12,
        alpha=0.8,
        linewidths=0,
    )
    colorbar = fig.colorbar(scatter, ax=ax)
    colorbar.set_label(color_label)
    ax.set_title(f"{split} node {node_name} PCA(mu_z), epoch {epoch}\n{title_suffix}")
    ax.set_xlabel(pca_suffix.split(", ")[0])
    ax.set_ylabel(pca_suffix.split(", ")[1])
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def pca_project_2d(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project rows to two PCA coordinates using NumPy SVD."""

    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"PCA input must be 2D; got shape {x.shape}")
    centered = x - x.mean(axis=0, keepdims=True)
    if centered.shape[0] < 2:
        return np.zeros((centered.shape[0], 2), dtype=np.float32), np.zeros(2)

    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    n_components = min(2, vt.shape[0])
    coords = centered @ vt[:n_components].T
    if n_components < 2:
        coords = np.pad(coords, ((0, 0), (0, 2 - n_components)))

    variance = (singular_values**2) / max(1, centered.shape[0] - 1)
    total_variance = variance.sum()
    explained = np.zeros(2, dtype=np.float64)
    if total_variance > 0:
        explained[:n_components] = variance[:n_components] / total_variance
    return coords[:, :2].astype(np.float32), explained


def unique_window_indices(run_ids: list[str], center_sec: np.ndarray) -> np.ndarray:
    """Return first occurrence of each physical window keyed by run and time."""

    seen = set()
    keep = []
    for idx, (run_id, center) in enumerate(zip(run_ids, center_sec, strict=True)):
        key = (str(run_id), round(float(center), 6))
        if key in seen:
            continue
        seen.add(key)
        keep.append(idx)
    return np.asarray(keep, dtype=np.int64)


def to_numpy_2d(values, name: str) -> np.ndarray:
    """Convert a tensor/array to a 2D NumPy array."""

    if isinstance(values, torch.Tensor):
        array = values.detach().cpu().numpy()
    else:
        array = np.asarray(values)
    if array.ndim != 2:
        raise ValueError(f"{name} must be 2D; got shape {array.shape}")
    return array


def to_numpy_1d(values, name: str) -> np.ndarray:
    """Convert a tensor/array to a 1D NumPy array."""

    if isinstance(values, torch.Tensor):
        array = values.detach().cpu().numpy()
    else:
        array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be 1D; got shape {array.shape}")
    return array


def evenly_spaced_indices(length: int, count: int) -> list[int]:
    """Pick readable window indices across a chunk."""

    if count >= length:
        return list(range(length))
    return np.linspace(0, length - 1, count, dtype=int).tolist()


def normalize_run_ids(run_ids, n_chunks: int) -> list[str]:
    """Return one displayable run id per plotted chunk."""

    if run_ids is None:
        return ["" for _ in range(n_chunks)]
    if isinstance(run_ids, torch.Tensor):
        values = run_ids.detach().cpu().tolist()
    else:
        values = list(run_ids)
    return [str(value) for value in values[:n_chunks]]
