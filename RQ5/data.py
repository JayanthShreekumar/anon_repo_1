"""DAMADICS chunks for training and chronological windows for evaluation.

Read the original 1 Hz recordings directly. Split manifests contain filenames,
not copies of the data. Fault annotations describe interventions on an actuator,
not a mask of broken sensors; zero means no documented artificial intervention.
"""

from __future__ import annotations

import argparse
import csv
from copy import copy
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from main import load_graph_config, load_toml_config


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = Path(__file__).with_name("damadics.toml")
CHANNELS = ("CV", "P1", "P2", "T", "X", "F")
# One-based source columns, in CHANNELS order, from the official tag table.
COLUMNS = {1: (6, 2, 3, 4, 7, 5), 2: (22, 18, 19, 20, 23, 21), 3: (28, 24, 25, 26, 29, 27)}


def fault_events() -> list[dict]:
    """Read the published episode index; a blank end is deliberately unknown."""
    with Path(__file__).with_name("faults.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [
        {
            "date": row["date"], "actuator": int(row["actuator"]),
            "code": int(row["fault_code"][1:]), "event_id": int(row["event_id"]),
            "start": int(row["start_s"]),
            "end": int(row["end_s"]) if row["end_s"] else None,
        }
        for row in rows
    ]


class DamadicsDataset(Dataset):
    """Return [K,C,L] chunks, or [C,L] streaming windows with chunk_length=None.

    Each item belongs to one daily recording. Training chunks reset history;
    evaluation items are ordered by date and time, with run_id identifying state
    boundaries. Mean/std are fitted only for training and reused for evaluation.
    The single neutral regime ID is a compatibility field, not a plant regime.
    """

    def __init__(
        self,
        split: str,
        data_dir: str | Path = ROOT / "datasets/damadics/files",
        split_dir: str | Path = Path(__file__).with_name("splits"),
        actuator: int = 1,
        channels: tuple[str, ...] = CHANNELS,
        window_seconds: float = 32,
        stride_seconds: float = 32,
        chunk_length: int | None = 8,
        regular_chunk_stride: int | None = None,
        normalize: bool = True,
        channel_mean=None,
        channel_std=None,
    ) -> None:
        assert split in {"train", "val", "test", "anomaly"}, split
        assert actuator in COLUMNS, "actuator must be 1, 2 or 3"
        assert channels and len(set(channels)) == len(channels)
        assert set(channels) <= set(CHANNELS), channels
        assert np.isfinite(window_seconds) and window_seconds >= 1
        assert np.isfinite(stride_seconds) and 1 <= stride_seconds <= window_seconds
        assert int(window_seconds) == window_seconds, "Use whole seconds at native 1 Hz"
        assert int(stride_seconds) == stride_seconds, "Use whole seconds at native 1 Hz"
        assert chunk_length is None or isinstance(chunk_length, int) and chunk_length >= 1
        assert (channel_mean is None) == (channel_std is None), "Provide both mean and std"
        assert split == "train" or not normalize or channel_mean is not None, (
            "Validation/test require training mean and std"
        )
        self.split, self.actuator = split, actuator
        self.channels = tuple(channels)
        self.sample_rate_hz = 1.0
        self.window_samples, self.stride_samples = int(window_seconds), int(stride_seconds)
        self.streaming = chunk_length is None
        self.chunk_length = 1 if self.streaming else chunk_length
        chunk_stride = self.chunk_length if regular_chunk_stride is None else regular_chunk_stride
        assert isinstance(chunk_stride, int) and chunk_stride >= 1
        assert not self.streaming or chunk_stride == 1, "Streaming must visit every window"
        self.normalize = normalize

        names = Path(split_dir, f"{split}.txt").read_text().splitlines()
        assert names and len(names) == len(set(names)), "Empty or duplicated split entries"
        assert all(Path(name).name == name and len(Path(name).stem) == 8 for name in names)
        self.files = tuple(sorted(
            (Path(data_dir, name) for name in names),
            key=lambda path: datetime.strptime(path.name, "%d%m%Y.txt"),
        ))
        events = fault_events()
        injection_days = {event["date"] for event in events}
        columns = [COLUMNS[actuator][CHANNELS.index(channel)] - 1 for channel in self.channels]
        self.runs = []
        for path in self.files:
            date = datetime.strptime(path.name, "%d%m%Y.txt").date().isoformat()
            # All model-selection splits exclude injection days. The separate
            # anomaly manifest is reserved for later detection experiments.
            assert split == "anomaly" or date not in injection_days, (
                f"Injection day in nominal {split} split: {path.name}"
            )
            values = np.loadtxt(path, dtype=np.float32)
            assert values.shape == (86400, 33), f"Unexpected daily file shape: {path}"
            assert np.array_equal(values[:, 0], np.arange(86400)), f"Invalid 1 Hz timestamps: {path}"
            x = np.ascontiguousarray(values[:, columns])
            assert np.isfinite(x).all(), f"Non-finite sensor values: {path}"
            time = values[:, 0].copy()
            code = np.zeros(len(time), dtype=np.int64)
            event_id = np.zeros(len(time), dtype=np.int64)
            for event in events:
                if event["actuator"] != actuator or event["date"] != date:
                    continue
                start, end = event["start"], event["end"]
                assert 0 <= start < len(time) and (end is None or start < end <= len(time))
                # Half-open intervals [start,end). Event 13's unbounded tail is
                # censored (-1), never silently called nominal or fully faulty.
                interval = slice(start, end)
                assert not event_id[interval].any(), "Overlapping episode annotations"
                code[interval] = -1 if end is None else event["code"]
                event_id[interval] = event["event_id"]
            starts = np.arange(0, len(time) - self.window_samples + 1, self.stride_samples)
            self.runs.append({"run_id": path.stem, "x": x, "time": time,
                              "starts": starts, "fault_code": code, "event_id": event_id})
        self.chunks = self._chunk_indices(chunk_stride)

        if not normalize:
            self.mean = np.zeros(len(self.channels), dtype=np.float32)
            self.std = np.ones(len(self.channels), dtype=np.float32)
        elif channel_mean is not None:
            self.mean = np.array(channel_mean, dtype=np.float32, copy=True)
            self.std = np.array(channel_std, dtype=np.float32, copy=True)
        else:
            # Count each raw training sample once, irrespective of overlap.
            samples = np.concatenate([run["x"] for run in self.runs])
            self.mean = samples.mean(axis=0, dtype=np.float64).astype(np.float32)
            self.std = samples.std(axis=0, dtype=np.float64).astype(np.float32)
        assert self.mean.shape == self.std.shape == (len(self.channels),)
        assert np.isfinite(self.mean).all() and np.isfinite(self.std).all()
        assert (self.std > 0).all(), "Cannot normalize a constant channel"

    @property
    def regime_to_id(self) -> dict[str, int]:
        return {"background": 0}

    def _chunk_indices(self, stride: int) -> list[tuple[int, int]]:
        assert isinstance(stride, int) and stride >= 1
        chunks = []
        for index, run in enumerate(self.runs):
            assert len(run["starts"]) >= self.chunk_length, f"No complete chunk in {run['run_id']}"
            chunks.extend((index, first) for first in range(
                0, len(run["starts"]) - self.chunk_length + 1, stride
            ))
        return chunks

    def as_chunks(self, length: int, stride: int) -> "DamadicsDataset":
        """Reuse loaded arrays for chunk-based validation loss and diagnostics."""
        assert isinstance(length, int) and length >= 2
        view = copy(self)
        view.streaming, view.chunk_length = False, length
        view.chunks = view._chunk_indices(stride)
        return view

    def file_stream(self, path: Path, max_windows: int = 0) -> "DamadicsDataset":
        """Expose one file to the existing streaming scorer without reloading it."""
        assert max_windows == 0 or max_windows >= 2
        run = self.runs[self.files.index(path)]
        view = copy(self)
        view.file_path = path
        view.files = (path,)
        view.streaming, view.chunk_length = True, 1
        starts = run["starts"][:max_windows] if max_windows else run["starts"]
        view.runs = [{**run, "starts": starts}]
        view.chunks = view._chunk_indices(1)
        view.raw_x, view.elapsed_sec = run["x"], run["time"]
        view.window_starts = starts
        view.streaming_stride_samples = self.stride_samples
        return view

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, index: int) -> dict:
        run_index, first = self.chunks[index]
        run = self.runs[run_index]
        starts = run["starts"][first:first + self.chunk_length]
        indices = starts[:, None] + np.arange(self.window_samples)
        x = run["x"][indices].transpose(0, 2, 1)
        if self.normalize:
            x = (x - self.mean[None, :, None]) / self.std[None, :, None]
        centers = run["time"][starts + self.window_samples // 2]
        delta_t = np.zeros(self.chunk_length, dtype=np.float32)
        delta_t[1:] = np.diff(centers)
        code = run["fault_code"][indices]
        # Any intervention overlap labels a window; unknown samples censor it.
        labels = np.where((code < 0).any(axis=1), -1, (code > 0).any(axis=1)).astype(np.int64)
        tensors = {
            "x": torch.from_numpy(np.ascontiguousarray(x)),
            "regime": torch.zeros(self.chunk_length, dtype=torch.long),
            "center_sec": torch.from_numpy(centers),
            "delta_t_sec": torch.from_numpy(delta_t),
            "sample_indices": torch.from_numpy(indices),
            "time_sec": torch.from_numpy(run["time"][indices]),
            "fault_code": torch.from_numpy(code),
            "event_id": torch.from_numpy(run["event_id"][indices]),
            "fault_label": torch.from_numpy(labels),
        }
        if self.streaming:
            tensors = {key: value[0] for key, value in tensors.items()}
            tensors["delta_t_sec"] = torch.tensor(float(self.stride_samples if first else 0))
        return {**tensors, "run_id": run["run_id"], "split": self.split, "actuator": self.actuator}


def make_damadics_datasets(config_path: str | Path = DEFAULT_CONFIG) -> dict[str, DamadicsDataset]:
    """Create nominal train/val/test splits; the anomaly holdout is not loaded."""
    path = Path(config_path)
    config = load_toml_config(path)
    graph = load_graph_config(path, config)
    data, state = config["data"], graph.state_space
    assert state.default_sample_rate_hz == 1.0, "This loader uses native DAMADICS 1 Hz"
    assert not config["model"]["regime"]["condition_scm"], "No plant regimes are supplied"
    split_dir = ROOT / data["split_dir"]
    names = [name for split in ("train", "val", "test")
             for name in (split_dir / f"{split}.txt").read_text().splitlines()]
    assert len(names) == len(set(names)), "A recording occurs in more than one split"
    kwargs = dict(
        data_dir=ROOT / data["data_dir"], split_dir=split_dir,
        actuator=data["actuator"], channels=tuple(graph.channel_order()),
        window_seconds=state.default_context_seconds,
        stride_seconds=state.default_stride_seconds, normalize=data["normalize"],
    )
    train = DamadicsDataset(split="train", chunk_length=state.default_chunk_length,
                           regular_chunk_stride=state.default_regular_chunk_stride, **kwargs)
    datasets = {"train": train}
    for split in ("val", "test"):
        datasets[split] = DamadicsDataset(split=split, chunk_length=None,
                                         channel_mean=train.mean, channel_std=train.std, **kwargs)
    return datasets


def make_damadics_dataloaders(config_path: str | Path = DEFAULT_CONFIG) -> dict[str, DataLoader]:
    config = load_toml_config(Path(config_path))
    loader = config["dataloader"]
    return {
        split: DataLoader(dataset, batch_size=(loader["batch_size"] if split == "train"
                                              else config["streaming_evaluation"]["batch_size"]),
                          shuffle=split == "train" and loader["shuffle_train"],
                          num_workers=loader["num_workers"],
                          generator=torch.Generator().manual_seed(config["experiment"]["seed"]))
        for split, dataset in make_damadics_datasets(config_path).items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect DAMADICS datasets; does not train a model.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    datasets = make_damadics_datasets(parser.parse_args().config)
    for split, dataset in datasets.items():
        print(f"{split}: {len(dataset.files)} files, {len(dataset)} items, "
              f"{dataset.window_samples} samples/window, x={tuple(dataset[0]['x'].shape)}")
    print("Channels:", datasets["train"].channels)
    print("Training mean:", datasets["train"].mean)
    print("Training std:", datasets["train"].std)
