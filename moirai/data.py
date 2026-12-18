"""Reuse the PIC-VAE parser, resampling, chunk indexing, and normalization."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from data.wr_state_space_dataset import WRStateSpaceDataset
from data.wr_streaming_dataset import WRStreamingWindowDataset


def training_dataset(config):
    """Use PIC-VAE's nominal chunks and transition oversampling unchanged."""

    state = config.graph.state_space
    # Pass the recorded channel order explicitly so statistics and model indices
    # agree without asking the dataset to reopen the original graph TOML.
    return WRStateSpaceDataset(
        data_dir=config.data_dir, boundaries_csv=config.boundaries_csv, split="train",
        graph_config=config.graph_source, channels=config.graph.channel_order(),
        sample_rate_hz=config.sample_rate_hz, window_seconds=config.window_seconds,
        stride_seconds=config.stride_seconds, chunk_length=state.default_chunk_length,
        regular_chunk_stride=state.default_regular_chunk_stride,
        transition_chunk_stride=state.default_transition_chunk_stride,
        oversample_transitions=True, normalize=config.normalize,
    )


def streaming_datasets(config, mean, std, split, files=None):
    """Load whole chronological files using checkpoint normalization statistics.

    Validation/test never estimate their own means or standard deviations, and
    whole-file scoring does not inherit training's transition oversampling.
    Regime boundaries are training-sampling annotations, not model inputs;
    validation/test do not read them. Explicit files may be corrupted copies.
    """

    paths = sorted(Path(config.data_dir, split).glob("*.txt")) if files is None else sorted(map(Path, files))
    assert paths, f"No files for split={split}"
    assert len({p.stem for p in paths}) == len(paths), "Duplicate telemetry run IDs"
    result = []
    for path in paths:
        result.append(WRStreamingWindowDataset(
            file_path=path, channels=config.graph.channel_order(),
            channel_mean=mean, channel_std=std, sample_rate_hz=config.sample_rate_hz,
            window_samples=config.window_samples, streaming_stride_samples=config.window_samples,
            normalize=config.normalize,
        ))
    return result


def prediction_batches(model, dataset, config, thresholds=None, gate=False, batch_size=8):
    """Supply one preceding window and carry selected context across batches."""

    # Multi-window batches form history from raw preceding windows. That is valid
    # without replacement; a gated rollout needs the immediately preceding gate's
    # output, so it must process one window at a time.
    assert not gate or batch_size == 1, "Gated chronology requires one window per batch"
    # Match PIC-VAE's warm-up: the first measured window seeds history only.
    previous = dataset[0]["x"].to(model.device)
    loader = DataLoader(Subset(dataset, range(1, len(dataset))), batch_size=batch_size)
    for batch in loader:
        current = batch["x"].to(model.device)
        history = torch.cat((previous.unsqueeze(0), current[:-1]), dim=0)
        result = model.transition(history, current, config.num_samples, thresholds, gate)
        # Preserve selected parent and target trajectories at the batch boundary.
        # In gate=False mode selected equals the original measured window.
        previous = result["selected"][-1]
        yield batch, result
