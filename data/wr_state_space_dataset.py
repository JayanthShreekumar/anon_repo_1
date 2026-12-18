#!/usr/bin/env python3
"""WR telemetry dataloaders for sequential state-space training.

The dataset returns short contiguous sequences of window states from one run:

    x:           [chunk_length, n_channels, window_samples]
    regime:      [chunk_length]
    delta_t_sec: [chunk_length]
    center_sec:  [chunk_length]

Files are split by directory name: `train/`, `val/`, and `test/`.
Use `make_wr_dataloaders` when creating train/val/test loaders together; it
computes normalization statistics from train files and reuses them for val/test.
"""

from __future__ import annotations

import argparse
import tomllib
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from main import load_graph_config


DEFAULT_SAMPLE_RATE_HZ = 2.0
DEFAULT_GRAPH_CONFIG = Path("configs/wr_engine_graph.toml")
ORPHAN_LONG_GAP_SECONDS = 60.0
MAX_ORPHAN_EDGE_ROWS = 100
KNOWN_INVALID_SENTINELS = {
    "CHTempPort": frozenset({-32768.0}),
}

REGIME_TO_ID = {
    "taxi_out": 0,
    "takeoff": 1,
    "cruise": 2,
    "landing": 3,
    "taxi_in": 4,
}
ID_TO_REGIME = {value: key for key, value in REGIME_TO_ID.items()}
TRANSITION_REGIME_IDS = {REGIME_TO_ID["takeoff"], REGIME_TO_ID["landing"]}


class WRStateSpaceDataset(Dataset):
    """Loads one split and returns contiguous chunks of window states."""

    def __init__(
        self,
        data_dir: str | Path = "datasets/wr_data",
        boundaries_csv: str | Path = "outputs/manual_regimes/manual_regime_boundaries.csv",
        split: str = "train",
        sample_rate_hz: float = DEFAULT_SAMPLE_RATE_HZ,
        window_seconds: float = 20.0,
        stride_seconds: float = 5.0,
        chunk_length: int = 16,
        regular_chunk_stride: int | None = None,
        transition_chunk_stride: int = 1,
        oversample_transitions: bool = True,
        graph_config: str | Path = DEFAULT_GRAPH_CONFIG,
        channels: Iterable[str] | None = None,
        normalize: bool = True,
        channel_mean: Iterable[float] | None = None,
        channel_std: Iterable[float] | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.boundaries_csv = Path(boundaries_csv)
        self.split = split
        self.graph_config = Path(graph_config)
        # The graph config is the normal source of truth for channel order.
        # Passing `channels` is only for tests or one-off experiments.
        self._channels = tuple(channels) if channels is not None else tuple(
            load_graph_channels(self.graph_config)
        )
        if not self._channels:
            raise ValueError("At least one channel is required")
        if len(set(self._channels)) != len(self._channels):
            raise ValueError(f"Channels must be unique: {list(self._channels)}")
        self.sample_rate_hz = float(sample_rate_hz)
        if self.sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be > 0")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        if stride_seconds <= 0:
            raise ValueError("stride_seconds must be > 0")
        self.window_samples = seconds_to_samples(window_seconds, self.sample_rate_hz)
        self.stride_samples = seconds_to_samples(stride_seconds, self.sample_rate_hz)
        self.chunk_length = int(chunk_length)
        self.regular_chunk_stride = (
            self.chunk_length if regular_chunk_stride is None else int(regular_chunk_stride)
        )
        self.transition_chunk_stride = int(transition_chunk_stride)
        self.oversample_transitions = bool(oversample_transitions)
        self.normalize = normalize

        if self.chunk_length < 1:
            raise ValueError("chunk_length must be >= 1")
        if self.regular_chunk_stride < 1:
            raise ValueError("regular_chunk_stride must be >= 1")
        if self.transition_chunk_stride < 1:
            raise ValueError("transition_chunk_stride must be >= 1")
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory does not exist: {self.data_dir}")
        if not self.boundaries_csv.exists():
            raise FileNotFoundError(f"Boundary CSV does not exist: {self.boundaries_csv}")

        boundaries = pd.read_csv(self.boundaries_csv).set_index("run_id")
        if boundaries.index.has_duplicates:
            duplicated = sorted(boundaries.index[boundaries.index.duplicated()].unique())
            raise ValueError(f"Boundary CSV has duplicate run_id values: {duplicated}")
        self.runs: list[dict] = []
        self.chunks: list[tuple[int, int]] = []

        # Load raw files for this split, resample each run, assign sample-level
        # regimes, and precompute the valid window start positions.
        self._load_split(boundaries)
        if not self.runs:
            raise RuntimeError(f"No runs loaded for split={self.split!r}")

        # For train this is computed from train samples. For val/test, pass the
        # train mean/std through `make_wr_dataloaders` to avoid leakage.
        self.mean, self.std = self._normalization_stats(channel_mean, channel_std)

        # Chunks are short contiguous sequences of windows. For training, chunks
        # containing takeoff/landing can be indexed densely to oversample those
        # short regimes. For validation/test, make_wr_dataloaders disables this
        # so repeated transition windows do not bias reported reconstruction
        # metrics.
        self._index_chunks()
        if not self.chunks:
            raise RuntimeError("No chunks were created. Reduce chunk_length or window settings.")

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        # `self.chunks` stores pointers, not copied data. Each pointer says:
        # take `chunk_length` consecutive windows from run `run_idx`, starting at
        # window index `first_window`.
        run_idx, first_window = self.chunks[index]
        run = self.runs[run_idx]
        window_slice = slice(first_window, first_window + self.chunk_length)
        starts = run["window_starts"][window_slice]

        # Materialize windows only when sampled. Each raw slice is
        # [window_samples, channels], then transposed to [channels, window_samples]
        # so the returned chunk is [chunk_length, channels, window_samples].
        windows = np.stack(
            [run["x"][start : start + self.window_samples].T for start in starts]
        ).astype(np.float32)
        if self.normalize:
            windows = (windows - self.mean[None, :, None]) / self.std[None, :, None]

        # delta_t_sec is the time gap between adjacent window centers. With a
        # fixed stride this should be constant after the first zero entry, but it
        # is returned explicitly for the transition model and for sanity checks.
        centers = run["window_center_sec"][window_slice].astype(np.float32)
        delta_t = np.zeros_like(centers)
        if len(delta_t) > 1:
            delta_t[1:] = np.diff(centers)

        return {
            "x": torch.as_tensor(windows, dtype=torch.float32),
            "regime": torch.as_tensor(run["window_regime"][window_slice], dtype=torch.long),
            "delta_t_sec": torch.as_tensor(delta_t, dtype=torch.float32),
            "center_sec": torch.as_tensor(centers, dtype=torch.float32),
            "run_id": run["run_id"],
            "split": run["split"],
        }

    @property
    def channels(self) -> list[str]:
        return list(self._channels)

    @property
    def regime_to_id(self) -> dict[str, int]:
        return dict(REGIME_TO_ID)

    def _load_split(self, boundaries: pd.DataFrame) -> None:
        # The split is determined entirely by the file directory:
        # datasets/wr_data/train, datasets/wr_data/val, datasets/wr_data/test.
        for path in sorted(self.data_dir.rglob("*.txt")):
            file_split = split_name(path, self.data_dir)
            if self.split != "all" and file_split != self.split:
                continue

            run_id = path.stem
            if run_id not in boundaries.index:
                raise ValueError(f"No boundary row found for run {run_id!r}")

            # Resample the full run to an exact fixed-rate grid before windowing,
            # so every window has a stable number of samples.
            elapsed_sec, x = read_and_resample_log(
                path=path,
                sample_rate_hz=self.sample_rate_hz,
                channels=self._channels,
            )

            # Convert manual boundary times into one regime id per resampled
            # timestamp. Window regimes are assigned in build_windows, with
            # takeoff/landing prioritized if they appear anywhere in a window.
            sample_regime = assign_regimes(elapsed_sec, boundaries.loc[run_id])

            # Window arrays are not copied here. We only store start indices and
            # metadata; actual slices are created in __getitem__.
            window_starts, window_centers, window_regime = build_windows(
                elapsed_sec=elapsed_sec,
                sample_regime=sample_regime,
                window_samples=self.window_samples,
                stride_samples=self.stride_samples,
            )
            
            if len(window_starts) == 0:
                continue

            self.runs.append(
                {
                    "run_id": run_id,
                    "split": file_split,
                    "elapsed_sec": elapsed_sec,
                    "x": x,
                    "sample_regime": sample_regime,
                    "window_starts": window_starts,
                    "window_center_sec": window_centers,
                    "window_regime": window_regime,
                }
            )

    def _normalization_stats(
        self,
        channel_mean: Iterable[float] | None,
        channel_std: Iterable[float] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self.normalize:
            return zeros_and_ones(len(self._channels))

        if channel_mean is not None or channel_std is not None:
            if channel_mean is None or channel_std is None:
                raise ValueError("channel_mean and channel_std must be provided together")
            mean = np.asarray(list(channel_mean), dtype=np.float32)
            std = np.asarray(list(channel_std), dtype=np.float32)
            if mean.shape != (len(self._channels),) or std.shape != (len(self._channels),):
                raise ValueError(
                    "channel_mean/channel_std must have length "
                    f"{len(self._channels)}"
                )
            return mean, np.where(std < 1e-6, 1.0, std).astype(np.float32)

        # Compute train statistics over all resampled samples, not over windows.
        # This avoids changing normalization when overlapping windows are used.
        samples = np.concatenate([run["x"] for run in self.runs], axis=0).astype(np.float32)
        mean = samples.mean(axis=0)
        std = samples.std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        return mean.astype(np.float32), std.astype(np.float32)

    def _index_chunks(self) -> None:
        # If any window in the candidate sequence touches takeoff/landing, index
        # nearby chunks densely. This intentionally oversamples contexts that
        # include transition regimes, even when the transition is near the edge
        # of the chunk.
        for run_idx, run in enumerate(self.runs):
            n_windows = len(run["window_starts"])
            last_start = n_windows - self.chunk_length
            first_window = 0
            while first_window <= last_start:
                self.chunks.append((run_idx, first_window))
                regime_slice = run["window_regime"][
                    first_window : first_window + self.chunk_length
                ]
                has_transition = (
                    self.oversample_transitions
                    and np.isin(regime_slice, list(TRANSITION_REGIME_IDS)).any()
                )
                if has_transition:
                    first_window += self.transition_chunk_stride
                else:
                    first_window += self.regular_chunk_stride

    def summary(self) -> pd.DataFrame:
        rows = []
        for run in self.runs:
            counts = pd.Series(run["window_regime"]).value_counts().to_dict()
            row = {
                "run_id": run["run_id"],
                "split": run["split"],
                "n_samples_resampled": len(run["elapsed_sec"]),
                "n_windows": len(run["window_starts"]),
            }
            for regime, regime_id in REGIME_TO_ID.items():
                row[f"windows_{regime}"] = int(counts.get(regime_id, 0))
            rows.append(row)
        return pd.DataFrame(rows)


def make_wr_dataloader(
    data_dir: str | Path = "datasets/wr_data",
    boundaries_csv: str | Path = "outputs/manual_regimes/manual_regime_boundaries.csv",
    split: str = "train",
    batch_size: int = 8,
    shuffle: bool = True,
    num_workers: int = 0,
    generator: torch.Generator | None = None,
    worker_init_fn: Callable[[int], None] | None = None,
    **dataset_kwargs,
) -> DataLoader:
    dataset = WRStateSpaceDataset(
        data_dir=data_dir,
        boundaries_csv=boundaries_csv,
        split=split,
        **dataset_kwargs,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=generator,
        worker_init_fn=worker_init_fn,
    )


def make_wr_dataloaders(
    data_dir: str | Path = "datasets/wr_data",
    boundaries_csv: str | Path = "outputs/manual_regimes/manual_regime_boundaries.csv",
    splits: Iterable[str] = ("train", "val", "test"),
    train_split: str = "train",
    batch_size: int = 8,
    shuffle_train: bool = True,
    shuffle_eval: bool = False,
    num_workers: int = 0,
    oversample_train_transitions: bool = True,
    generator: torch.Generator | None = None,
    worker_init_fn: Callable[[int], None] | None = None,
    **dataset_kwargs,
) -> dict[str, DataLoader]:
    split_list = list(splits)
    if train_split not in split_list:
        raise ValueError(f"train_split={train_split!r} must be included in splits")
    if "oversample_transitions" in dataset_kwargs:
        oversample_train_transitions = bool(dataset_kwargs.pop("oversample_transitions"))

    # Build train first because its resampled samples define normalization.
    train_dataset = WRStateSpaceDataset(
        data_dir=data_dir,
        boundaries_csv=boundaries_csv,
        split=train_split,
        oversample_transitions=oversample_train_transitions,
        **dataset_kwargs,
    )
    loaders = {
        train_split: DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=shuffle_train,
            num_workers=num_workers,
            generator=generator,
            worker_init_fn=worker_init_fn,
        )
    }

    for split in split_list:
        if split == train_split:
            continue

        # Val/test reuse train statistics. They still load their own files and
        # boundaries, but they do not estimate normalization from evaluation data.
        dataset = WRStateSpaceDataset(
            data_dir=data_dir,
            boundaries_csv=boundaries_csv,
            split=split,
            channel_mean=train_dataset.mean,
            channel_std=train_dataset.std,
            oversample_transitions=False,
            **dataset_kwargs,
        )
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle_eval,
            num_workers=num_workers,
            generator=generator,
            worker_init_fn=worker_init_fn,
        )
    return loaders


def seconds_to_samples(seconds: float, sample_rate_hz: float) -> int:
    return max(1, int(round(seconds * sample_rate_hz)))


def split_name(path: Path, data_dir: Path) -> str:
    rel = path.relative_to(data_dir)
    if len(rel.parts) > 1 and rel.parts[0] in {"train", "val", "test", "raw"}:
        return rel.parts[0]
    return "all"


def load_graph_channels(path: str | Path) -> list[str]:
    """Return graph channels in graph topological order."""

    return load_graph_config(Path(path)).channel_order()


def orphan_free_bounds(elapsed_sec: np.ndarray) -> tuple[int, int]:
    """Return bounds with tiny fragments removed from both ends."""

    start = 0
    stop = len(elapsed_sec)

    while stop - start > 1:
        gaps = np.diff(elapsed_sec[start:stop])
        long_gaps = np.flatnonzero(gaps >= ORPHAN_LONG_GAP_SECONDS) + 1
        if len(long_gaps) == 0 or int(long_gaps[0]) > MAX_ORPHAN_EDGE_ROWS:
            break
        start += int(long_gaps[0])

    while stop - start > 1:
        gaps = np.diff(elapsed_sec[start:stop])
        long_gaps = np.flatnonzero(gaps >= ORPHAN_LONG_GAP_SECONDS) + 1
        if len(long_gaps) == 0:
            break
        tail_start = start + int(long_gaps[-1])
        if stop - tail_start > MAX_ORPHAN_EDGE_ROWS:
            break
        stop = tail_start

    return start, stop


def replace_known_sentinels(values: pd.DataFrame) -> pd.DataFrame:
    """Carry valid sensor values across known numeric missing-value sentinels."""

    cleaned = values.copy()
    for channel, sentinels in KNOWN_INVALID_SENTINELS.items():
        if channel not in cleaned.columns:
            continue
        invalid = cleaned[channel].isin(sentinels)
        if invalid.any():
            # Sensor samples are chronological here. Prefer the last valid
            # observation; backfill only when a file starts with a sentinel.
            cleaned[channel] = cleaned[channel].mask(invalid).ffill().bfill()
    return cleaned


def read_and_resample_log(
    path: Path,
    sample_rate_hz: float,
    channels: Iterable[str],
) -> tuple[np.ndarray, np.ndarray]:
    channel_list = list(channels)
    df = pd.read_csv(path, sep=r"\s+", skip_blank_lines=True)
    missing = [column for column in channel_list if column not in df]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")

    values = df[channel_list]

    # Prefer true timestamps from the log. If a file has invalid timestamps,
    # assume rows are already sampled at the requested rate. Edge-orphan
    # removal requires valid timestamps and therefore applies to the normal path.
    timestamp = pd.to_datetime(
        df["Date(UTC)"].astype(str) + " " + df["Time(UTC)"].astype(str),
        utc=True,
        errors="coerce",
    )
    if timestamp.notna().all():
        elapsed = (timestamp - timestamp.iloc[0]).dt.total_seconds().to_numpy(np.float64)

        # Sort and de-duplicate before detecting gaps. The fixed edge rule runs
        # before value filling, resampling, windowing, and chunking.
        order = np.argsort(elapsed)
        elapsed = elapsed[order]
        values = values.iloc[order].reset_index(drop=True)
        elapsed, unique_idx = np.unique(elapsed, return_index=True)
        values = values.iloc[unique_idx].reset_index(drop=True)
        start, stop = orphan_free_bounds(elapsed)
        elapsed = elapsed[start:stop]
        values = values.iloc[start:stop].reset_index(drop=True)
    else:
        elapsed = np.arange(len(df), dtype=np.float64) / sample_rate_hz

    # Convert selected channels to numeric, replace known numeric missing-value
    # sentinels, and fill ordinary missing values before interpolation. Known
    # sentinels use carry-forward rather than interpolation so a single invalid
    # sensor sample cannot create a synthetic temperature spike.
    values = values.apply(pd.to_numeric, errors="coerce")
    values = replace_known_sentinels(values)
    values = values.interpolate(limit_direction="both").ffill().bfill()
    missing_after_fill = values.columns[values.isna().any()].tolist()
    if missing_after_fill:
        raise ValueError(
            f"{path} has no valid numeric samples for channels: {missing_after_fill}"
        )
    raw = values.to_numpy(np.float32)

    # This is the actual resampling step: create a uniform time grid and
    # interpolate each channel onto it. Starting at the first retained elapsed
    # time prevents a removed leading orphan from being recreated by np.interp.
    dt_sec = 1.0 / sample_rate_hz
    grid = np.arange(
        elapsed[0],
        elapsed[-1] + 0.5 * dt_sec,
        dt_sec,
        dtype=np.float64,
    )
    x = np.empty((len(grid), len(channel_list)), dtype=np.float32)
    for channel_idx in range(len(channel_list)):
        x[:, channel_idx] = np.interp(grid, elapsed, raw[:, channel_idx]).astype(np.float32)
    return grid.astype(np.float32), x


def assign_regimes(elapsed_sec: np.ndarray, boundary: pd.Series) -> np.ndarray:
    # Start with the final regime, then overwrite earlier intervals. The result
    # is one integer regime label for every resampled timestamp.
    regimes = np.full(len(elapsed_sec), REGIME_TO_ID["taxi_in"], dtype=np.int64)
    regimes[elapsed_sec < float(boundary["boundary_4_sec"])] = REGIME_TO_ID["landing"]
    regimes[elapsed_sec < float(boundary["boundary_3_sec"])] = REGIME_TO_ID["cruise"]
    regimes[elapsed_sec < float(boundary["boundary_2_sec"])] = REGIME_TO_ID["takeoff"]
    regimes[elapsed_sec < float(boundary["boundary_1_sec"])] = REGIME_TO_ID["taxi_out"]
    return regimes


def build_windows(
    elapsed_sec: np.ndarray,
    sample_regime: np.ndarray,
    window_samples: int,
    stride_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # A window is one state token W_k. Here we only decide where each W_k starts,
    # where its center is, and which regime it belongs to.
    # If any sample inside the window is a transition, mark the whole window as
    # transition. Takeoff has priority over landing if both appear in one window.
    # The same stride is used for every regime so each transition step represents
    # the same elapsed time. Regime imbalance is handled later by chunk sampling.
    starts = []
    centers = []
    regimes = []

    start = 0
    while start + window_samples <= len(elapsed_sec):
        center = start + window_samples // 2
        window_regimes = sample_regime[start : start + window_samples]
        regime_id = window_regime_id(window_regimes, int(sample_regime[center]))
        starts.append(start)
        centers.append(float(elapsed_sec[center]))
        regimes.append(regime_id)

        start += stride_samples

    return (
        np.asarray(starts, dtype=np.int64),
        np.asarray(centers, dtype=np.float32),
        np.asarray(regimes, dtype=np.int64),
    )


def window_regime_id(window_regimes: np.ndarray, fallback_regime: int) -> int:
    """Assign one regime to a window, prioritizing short transition regimes."""

    takeoff = REGIME_TO_ID["takeoff"]
    landing = REGIME_TO_ID["landing"]
    if np.any(window_regimes == takeoff):
        return takeoff
    if np.any(window_regimes == landing):
        return landing
    return fallback_regime


def zeros_and_ones(n_channels: int) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.zeros(n_channels, dtype=np.float32),
        np.ones(n_channels, dtype=np.float32),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test the WR state-space dataloader.")
    parser.add_argument(
        "--graph",
        type=Path,
        default=DEFAULT_GRAPH_CONFIG,
        help="TOML graph/config file whose [state_space] values set dataloader defaults.",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("datasets/wr_data"))
    parser.add_argument(
        "--boundaries-csv",
        type=Path,
        default=Path("outputs/manual_regimes/manual_regime_boundaries.csv"),
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--sample-rate-hz", type=float, default=None)
    parser.add_argument("--window-seconds", type=float, default=None)
    parser.add_argument("--stride-seconds", type=float, default=None)
    parser.add_argument(
        "--regular-chunk-stride",
        type=int,
        default=None,
        help="Chunk-index stride outside takeoff/landing. Overrides TOML if set.",
    )
    parser.add_argument(
        "--transition-chunk-stride",
        type=int,
        default=None,
        help="Chunk-index stride for chunks containing takeoff or landing.",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--chunk-length", type=int, default=None)
    parser.add_argument("--all-splits", action="store_true")
    return parser.parse_args()


def dataloader_kwargs_from_args(args: argparse.Namespace) -> dict:
    # Start from TOML so edits to configs/wr_engine_graph.toml control the
    # dataloader. Explicit CLI values override TOML values.
    defaults = load_state_space_defaults(args.graph)
    chunk_length = args.chunk_length if args.chunk_length is not None else defaults["chunk_length"]
    regular_chunk_stride = (
        args.regular_chunk_stride
        if args.regular_chunk_stride is not None
        else defaults["regular_chunk_stride"]
    )
    transition_chunk_stride = (
        args.transition_chunk_stride
        if args.transition_chunk_stride is not None
        else defaults["transition_chunk_stride"]
    )
    return {
        "graph_config": args.graph,
        "sample_rate_hz": (
            args.sample_rate_hz
            if args.sample_rate_hz is not None
            else defaults["sample_rate_hz"]
        ),
        "window_seconds": (
            args.window_seconds
            if args.window_seconds is not None
            else defaults["window_seconds"]
        ),
        "stride_seconds": (
            args.stride_seconds
            if args.stride_seconds is not None
            else defaults["stride_seconds"]
        ),
        "regular_chunk_stride": regular_chunk_stride,
        "transition_chunk_stride": transition_chunk_stride,
        "chunk_length": chunk_length,
    }


def load_state_space_defaults(
    path: Path,
    raw_config: dict | None = None,
) -> dict:
    defaults = {
        "sample_rate_hz": DEFAULT_SAMPLE_RATE_HZ,
        "window_seconds": 20.0,
        "stride_seconds": 5.0,
        "chunk_length": 16,
        "regular_chunk_stride": None,
        "transition_chunk_stride": 1,
    }
    if path is None:
        return defaults
    if not path.exists():
        raise FileNotFoundError(f"Graph config does not exist: {path}")

    if raw_config is None:
        with path.open("rb") as handle:
            config = tomllib.load(handle)
    else:
        config = raw_config
    state_space = config.get("state_space", {})
    defaults.update(
        {
            "sample_rate_hz": float(
                state_space.get("default_sample_rate_hz", defaults["sample_rate_hz"])
            ),
            "window_seconds": float(
                state_space.get("default_context_seconds", defaults["window_seconds"])
            ),
            "stride_seconds": float(
                state_space.get("default_stride_seconds", defaults["stride_seconds"])
            ),
            "chunk_length": int(
                state_space.get("default_chunk_length", defaults["chunk_length"])
            ),
            "regular_chunk_stride": int(
                state_space.get(
                    "default_regular_chunk_stride",
                    state_space.get("default_chunk_length", defaults["chunk_length"]),
                )
            ),
            "transition_chunk_stride": int(
                state_space.get(
                    "default_transition_chunk_stride",
                    defaults["transition_chunk_stride"],
                )
            ),
        }
    )
    return defaults


def main() -> None:
    args = parse_args()
    dataset_kwargs = dataloader_kwargs_from_args(args)

    if args.all_splits:
        loaders = make_wr_dataloaders(
            data_dir=args.data_dir,
            boundaries_csv=args.boundaries_csv,
            batch_size=args.batch_size,
            **dataset_kwargs,
        )
        train_dataset = loaders["train"].dataset
        print(f"channels: {train_dataset.channels}")
        print(f"settings: {dataset_kwargs}")
        print(f"train_mean: {train_dataset.mean.tolist()}")
        print(f"train_std: {train_dataset.std.tolist()}")
        print()
        for split, loader in loaders.items():
            dataset = loader.dataset
            batch = next(iter(loader))
            print(
                f"{split}: runs={len(dataset.runs)} chunks={len(dataset)} "
                f"oversample_transitions={dataset.oversample_transitions} "
                f"x={tuple(batch['x'].shape)}"
            )
        return

    loader = make_wr_dataloader(
        data_dir=args.data_dir,
        boundaries_csv=args.boundaries_csv,
        split=args.split,
        batch_size=args.batch_size,
        **dataset_kwargs,
    )
    dataset = loader.dataset
    print(dataset.summary().to_string(index=False))
    print()
    print(f"channels: {dataset.channels}")
    print(f"settings: {dataset_kwargs}")
    print(f"oversample_transitions: {dataset.oversample_transitions}")
    print(f"regime_to_id: {dataset.regime_to_id}")
    print(f"n_chunks: {len(dataset)}")
    batch = next(iter(loader))
    print(f"x: {tuple(batch['x'].shape)}")
    print(f"regime: {tuple(batch['regime'].shape)}")
    print(f"delta_t_sec: {tuple(batch['delta_t_sec'].shape)}")
    print(f"example run_ids: {batch['run_id'][: min(3, len(batch['run_id']))]}")


if __name__ == "__main__":
    main()
