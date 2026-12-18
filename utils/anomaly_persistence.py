"""Shared consecutive-window anomaly persistence for offline and live streams."""

from __future__ import annotations

import numpy as np


def consecutive_persistence(
    raw_flags: np.ndarray,
    required_steps: int,
    initial_run_lengths: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return persistent flags, per-window run lengths, and final run lengths.

    A persistent flag remains true for every bad window at or beyond the
    threshold. Thus six consecutive bad windows with ``required_steps=5``
    produce two adjacent persistent flags. A good window resets only its own
    channel's run length.
    """

    flags = np.asarray(raw_flags, dtype=bool)
    if flags.ndim != 2:
        raise ValueError("raw_flags must have shape [windows, channels]")
    required = int(required_steps)
    if required < 1:
        raise ValueError("required_steps must be >= 1")

    channels = flags.shape[1]
    if initial_run_lengths is None:
        running = np.zeros(channels, dtype=np.int64)
    else:
        running = np.asarray(initial_run_lengths, dtype=np.int64).copy()
        if running.shape != (channels,):
            raise ValueError("initial_run_lengths must have shape [channels]")
        if bool((running < 0).any()):
            raise ValueError("initial_run_lengths must be nonnegative")

    run_lengths = np.zeros(flags.shape, dtype=np.int64)
    persistent = np.zeros(flags.shape, dtype=bool)
    for window_index, window_flags in enumerate(flags):
        running = np.where(window_flags, running + 1, 0)
        run_lengths[window_index] = running
        persistent[window_index] = running >= required

    return persistent, run_lengths, running
