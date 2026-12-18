"""Individual rolling WR windows for stateful validation and test simulation.

Training still uses :class:`WRStateSpaceDataset`, whose items contain K windows
for efficient sequence-loss optimization. This module is intentionally separate:
it exposes one chronological window at a time and never constructs a test chunk.

With a 16-second window, 2 Hz sampling, and a 2-second streaming stride:

    window 0 -> samples [0, 31]
    window 1 -> samples [4, 35]
    window 2 -> samples [8, 39]

The first window initializes the observed latent state. Each later window is a
single SCM transition from the previous rolling window.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from data.wr_state_space_dataset import (
    REGIME_TO_ID,
    assign_regimes,
    read_and_resample_log,
    window_regime_id,
)


class WRStreamingWindowDataset(Dataset):
    """Return one rolling window for each chronological streaming update.

    This dataset is intentionally a file-level evaluation dataset, not a
    replacement for :class:`WRStateSpaceDataset` during training. One item has
    no chunk dimension:

        x:              [channels, window_samples]
        regime:         scalar window regime id
        center_sec:     scalar elapsed time at the window center
        sample_indices: [window_samples]
        time_sec:       [window_samples]

    ``channel_mean`` and ``channel_std`` must come from the training split. The
    class never estimates statistics from the supplied validation/test file;
    doing so would leak evaluation-distribution information into the model.

    ``streaming_stride_samples`` controls the distance between *complete
    windows*. When it is smaller than ``window_samples``, adjacent items overlap.
    The dataset reports physical sample indices so downstream code can separate
    the overlapping history from the newly arrived tail.
    """

    def __init__(
        self,
        file_path: str | Path,
        channels: Iterable[str],
        channel_mean: Iterable[float],
        channel_std: Iterable[float],
        sample_rate_hz: float,
        window_samples: int,
        streaming_stride_samples: int,
        normalize: bool = True,
        boundary: pd.Series | None = None,
        require_regime: bool = False,
    ) -> None:
        # Store a canonical, immutable description of the stream before reading
        # any telemetry. ``channels`` retains graph-config order; the encoder and
        # normalization vectors both rely on this exact order.
        self.file_path = Path(file_path)
        self.channels = tuple(channels)
        self.sample_rate_hz = float(sample_rate_hz)
        self.window_samples = int(window_samples)
        self.streaming_stride_samples = int(streaming_stride_samples)
        self.normalize = bool(normalize)

        if not self.file_path.exists():
            raise FileNotFoundError(f"Telemetry file does not exist: {self.file_path}")
        if not self.channels:
            raise ValueError("channels must not be empty")
        if self.sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be > 0")
        if self.window_samples < 1:
            raise ValueError("window_samples must be >= 1")
        if self.streaming_stride_samples < 1:
            raise ValueError("streaming_stride_samples must be >= 1")
        if self.streaming_stride_samples > self.window_samples:
            raise ValueError(
                "streaming_stride_samples must not exceed window_samples; "
                "otherwise unscored gaps would occur between windows"
            )
        if require_regime and boundary is None:
            raise ValueError(
                f"Regime conditioning is enabled, but no boundary exists for {self.file_path.stem!r}"
            )

        # Per-channel vectors have shape [C]. Broadcasting them as [C,1] below
        # normalizes every channel independently over its temporal axis.
        self.mean = np.asarray(tuple(channel_mean), dtype=np.float32)
        self.std = np.asarray(tuple(channel_std), dtype=np.float32)
        expected_shape = (len(self.channels),)
        if self.mean.shape != expected_shape or self.std.shape != expected_shape:
            raise ValueError(
                f"channel_mean/channel_std must have shape {expected_shape}; "
                f"got {self.mean.shape} and {self.std.shape}"
            )
        # A constant training channel would otherwise divide by zero. Replacing
        # its tiny standard deviation with one leaves that centered channel
        # unchanged while keeping all outputs finite.
        self.std = np.where(self.std < 1e-6, 1.0, self.std).astype(np.float32)

        # Reuse the training loader's parser and resampler so edge-orphan
        # removal, timestamps, interpolation, and channel selection are
        # identical in both paths.
        # raw_x remains in physical units with shape [file_samples,C]; normalized
        # tensors are created lazily by __getitem__.
        self.elapsed_sec, self.raw_x = read_and_resample_log(
            path=self.file_path,
            sample_rate_hz=self.sample_rate_hz,
            channels=self.channels,
        )
        if len(self.raw_x) < self.window_samples:
            raise ValueError(
                f"{self.file_path.name} has {len(self.raw_x)} resampled samples, "
                f"but one window requires {self.window_samples}"
            )

        if boundary is None:
            # The value is ignored when regime conditioning is disabled. A
            # concrete id keeps the item format stable in both model modes.
            self.sample_regime = np.full(
                len(self.elapsed_sec),
                REGIME_TO_ID["cruise"],
                dtype=np.int64,
            )
        else:
            self.sample_regime = assign_regimes(self.elapsed_sec, boundary)

        # Only starts for complete windows are retained. For T=32 and stride=4,
        # starts are 0,4,8,... and each item ends at start+31. Any final partial
        # window is intentionally excluded because the trained encoder requires
        # exactly T samples.
        self.window_starts = np.arange(
            0,
            len(self.raw_x) - self.window_samples + 1,
            self.streaming_stride_samples,
            dtype=np.int64,
        )
        if len(self.window_starts) < 2:
            raise ValueError(
                f"{self.file_path.name} needs at least two streaming windows "
                "to initialize state and evaluate one transition"
            )

    def __len__(self) -> int:
        return len(self.window_starts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        """Materialize one complete window and its physical-time metadata.

        The returned ``sample_indices`` are file-global indices, not offsets
        inside the window. Evaluation uses them to align reconstructed windows
        and retain each sample's first online-tail prediction without counting
        overlapping history more than once.
        """

        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)

        start = int(self.window_starts[index])
        stop = start + self.window_samples
        center = start + self.window_samples // 2

        # One item is [C,T], not [K,C,T]. The server carries the previous
        # observed latent explicitly between calls instead of rebuilding K
        # historical windows for every update.
        window = self.raw_x[start:stop].T.astype(np.float32, copy=True)
        if self.normalize:
            window = (window - self.mean[:, None]) / self.std[:, None]

        # Collapse sample-level labels to one window-level SCM condition using
        # the same transition-priority rule as training. The id is returned even
        # for an unconditioned model so the item schema does not change.
        regime = window_regime_id(
            self.sample_regime[start:stop],
            int(self.sample_regime[center]),
        )
        sample_indices = np.arange(start, stop, dtype=np.int64)
        return {
            "x": torch.as_tensor(window, dtype=torch.float32),
            "regime": torch.tensor(regime, dtype=torch.long),
            "center_sec": torch.tensor(
                self.elapsed_sec[center],
                dtype=torch.float32,
            ),
            "sample_indices": torch.as_tensor(sample_indices, dtype=torch.long),
            "time_sec": torch.as_tensor(
                self.elapsed_sec[start:stop],
                dtype=torch.float32,
            ),
            "window_start_sample": torch.tensor(start, dtype=torch.long),
            "window_end_sample": torch.tensor(stop - 1, dtype=torch.long),
            "run_id": self.file_path.stem,
        }

    @property
    def initialization_end_seconds(self) -> float:
        """Time when the first window has arrived and state can be initialized."""

        return float(self.elapsed_sec[self.window_samples - 1])

    @property
    def first_score_seconds(self) -> float:
        """Time when the second window arrives and the first transition is scored."""

        first_scored_end = self.streaming_stride_samples + self.window_samples - 1
        return float(self.elapsed_sec[first_scored_end])
