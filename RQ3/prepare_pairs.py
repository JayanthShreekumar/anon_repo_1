#!/usr/bin/env python3
"""Detect fine throttle transitions, match stable baselines, and plot pairs.

Event selection uses throttle only.  Pre-event EGT history may contribute to
matching, but final-window EGT is never used to detect, rank, or match a pair.
Window geometry is read from the checkpoint's verified training configuration.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/vae_scm_matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.backends.backend_pdf import PdfPages

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.wr_state_space_dataset import read_and_resample_log
from main import load_graph_config
from utils.checkpointing import load_checkpoint_config
from utils.training import config_to_jsonable
from utils.wr_scm_flow_config import WRSCMFlowConfig


DEFAULT_RUN_DIR = Path(
    "outputs/experiments/new_graph_fb0_r03_src165543_20260907_115708"
)
DEFAULT_OUTPUT_DIR = Path(
    "outputs/RQ3/new_graph_fb0_r03_src165543_20260907_115708_transition_pairs"
)
THROTTLE_CHANNEL = "HirthThrottleP"
EGT_CHANNEL = "EGTp"
REGIMES = ("taxi_out", "takeoff", "cruise", "landing", "taxi_in")


@dataclass
class RunData:
    run_id: str
    split: str
    path: Path
    elapsed_sec: np.ndarray
    x: np.ndarray
    boundary: pd.Series


@dataclass(frozen=True)
class Geometry:
    sample_rate_hz: float
    window_seconds: float
    stride_seconds: float
    chunk_length: int
    window_samples: int
    stride_samples: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoint_best_streaming_crps.pt"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--split", default="test")
    parser.add_argument("--calibration-split", default="val")
    parser.add_argument("--max-plots", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--detector-seconds",
        type=float,
        default=10.0,
        help="Duration on each side of a candidate throttle change.",
    )
    parser.add_argument(
        "--event-quantile",
        type=float,
        default=0.90,
        help="Validation quantile of absolute sustained throttle changes.",
    )
    parser.add_argument(
        "--stability-quantile",
        type=float,
        default=0.75,
        help="Validation quantile used to limit pre-event throttle variation.",
    )
    parser.add_argument(
        "--min-event-separation-seconds",
        type=float,
        default=32.0,
    )
    parser.add_argument(
        "--allow-cross-run-controls",
        action="store_true",
        help="Fall back to baselines from another flight when necessary.",
    )
    return parser.parse_args()


def whole_samples(seconds: float, rate: float, name: str) -> int:
    raw = seconds * rate
    rounded = int(round(raw))
    if rounded < 1 or not math.isclose(raw, rounded, abs_tol=1e-8):
        raise ValueError(f"{name}={seconds} does not map to a positive whole sample")
    return rounded


def load_saved_setup(config: WRSCMFlowConfig) -> tuple[dict, Geometry, list[str]]:
    saved = config_to_jsonable(config)

    rate = float(saved["sample_rate_hz"])
    window_seconds = float(saved["window_seconds"])
    stride_seconds = float(saved["stride_seconds"])
    geometry = Geometry(
        sample_rate_hz=rate,
        window_seconds=window_seconds,
        stride_seconds=stride_seconds,
        chunk_length=int(saved["chunk_length"]),
        window_samples=whole_samples(window_seconds, rate, "window_seconds"),
        stride_samples=whole_samples(stride_seconds, rate, "stride_seconds"),
    )

    # Training orders channels by graph topology rather than TOML declaration
    # order. Pair extraction must use the same convention as the checkpoint.
    channels = load_graph_config(Path(saved["graph_path"])).channel_order()
    if THROTTLE_CHANNEL not in channels or EGT_CHANNEL not in channels:
        raise ValueError("Saved graph must contain throttle and EGT channels")
    return saved, geometry, channels


def load_boundaries(path: Path) -> pd.DataFrame:
    boundaries = pd.read_csv(path).set_index("run_id")
    if boundaries.index.has_duplicates:
        raise ValueError("Boundary CSV contains duplicate run_id values")
    return boundaries


def load_runs(
    data_dir: Path,
    split: str,
    boundaries: pd.DataFrame,
    geometry: Geometry,
    channels: list[str],
) -> list[RunData]:
    runs = []
    for path in sorted((data_dir / split).glob("*.txt")):
        if path.stem not in boundaries.index:
            raise ValueError(f"No regime boundary row for {path.stem!r}")
        elapsed, x = read_and_resample_log(path, geometry.sample_rate_hz, channels)
        runs.append(
            RunData(
                run_id=path.stem,
                split=split,
                path=path,
                elapsed_sec=elapsed,
                x=x,
                boundary=boundaries.loc[path.stem],
            )
        )
    if not runs:
        raise RuntimeError(f"No telemetry files found for split={split!r}")
    return runs


def regime_at(boundary: pd.Series, elapsed_sec: float) -> str:
    for index, column in enumerate(
        ("boundary_1_sec", "boundary_2_sec", "boundary_3_sec", "boundary_4_sec")
    ):
        if elapsed_sec < float(boundary[column]):
            return REGIMES[index]
    return REGIMES[-1]


def sustained_change_statistics(
    throttle: np.ndarray, side_samples: int
) -> tuple[np.ndarray, np.ndarray]:
    shifts = []
    pre_stability = []
    for index in range(side_samples, len(throttle) - side_samples):
        before = throttle[index - side_samples : index]
        after = throttle[index : index + side_samples]
        shifts.append(float(np.median(after) - np.median(before)))
        pre_stability.append(float(np.std(before)))
    return np.asarray(shifts), np.asarray(pre_stability)


def calibrate_detector(
    runs: list[RunData], throttle_index: int, side_samples: int,
    event_quantile: float, stability_quantile: float,
) -> tuple[float, float]:
    shifts = []
    stability = []
    for run in runs:
        run_shifts, run_stability = sustained_change_statistics(
            run.x[:, throttle_index], side_samples
        )
        shifts.append(np.abs(run_shifts))
        stability.append(run_stability)
    amplitude = float(np.quantile(np.concatenate(shifts), event_quantile))
    stable = float(np.quantile(np.concatenate(stability), stability_quantile))
    return max(amplitude, 1e-6), max(stable, 1e-6)


def detect_events(
    runs: list[RunData], geometry: Geometry, throttle_index: int,
    side_samples: int, amplitude_threshold: float, stability_threshold: float,
    min_separation_samples: int,
) -> pd.DataFrame:
    rows = []
    history_span = (geometry.chunk_length - 1) * geometry.stride_samples
    for run in runs:
        throttle = run.x[:, throttle_index]
        candidates = []
        lower = max(side_samples, history_span)
        upper = min(len(throttle) - side_samples, len(throttle) - geometry.window_samples + 1)
        for index in range(lower, upper):
            before = throttle[index - side_samples : index]
            after = throttle[index : index + side_samples]
            pre_median = float(np.median(before))
            post_median = float(np.median(after))
            delta = post_median - pre_median
            pre_std = float(np.std(before))
            if abs(delta) < amplitude_threshold or pre_std > stability_threshold:
                continue
            direction = 1.0 if delta > 0.0 else -1.0
            persistent_fraction = float(
                np.mean(direction * (after - pre_median) >= 0.5 * amplitude_threshold)
            )
            if persistent_fraction < 0.6:
                continue
            candidates.append((abs(delta), index, delta, pre_median, post_median, pre_std, persistent_fraction))

        accepted = []
        for candidate in sorted(candidates, reverse=True):
            index = candidate[1]
            if all(abs(index - kept[1]) >= min_separation_samples for kept in accepted):
                accepted.append(candidate)

        for score, index, delta, pre, post, pre_std, persistent_fraction in sorted(
            accepted, key=lambda value: value[1]
        ):
            event_sec = float(run.elapsed_sec[index])
            rows.append(
                {
                    "event_id": f"{run.run_id}__{index}",
                    "run_id": run.run_id,
                    "split": run.split,
                    "event_sample": index,
                    "event_time_sec": event_sec,
                    "direction": "increase" if delta > 0.0 else "decrease",
                    "pre_regime": regime_at(run.boundary, event_sec - 1.0 / geometry.sample_rate_hz),
                    "coarse_event_regime": regime_at(run.boundary, event_sec),
                    "pre_throttle": pre,
                    "post_throttle": post,
                    "throttle_change": delta,
                    "pre_throttle_std": pre_std,
                    "persistent_fraction": persistent_fraction,
                    "score": score,
                }
            )
    return pd.DataFrame(rows)


def extract_chunk(run: RunData, final_start: int, geometry: Geometry) -> np.ndarray:
    first_start = final_start - (geometry.chunk_length - 1) * geometry.stride_samples
    starts = first_start + np.arange(geometry.chunk_length) * geometry.stride_samples
    return np.stack(
        [run.x[start : start + geometry.window_samples] for start in starts]
    )


def history_feature(
    run: RunData, final_start: int, geometry: Geometry, channel_scale: np.ndarray
) -> np.ndarray:
    chunk = extract_chunk(run, final_start, geometry)
    history_means = chunk[:-1].mean(axis=1)
    return (history_means / channel_scale[None, :]).reshape(-1)


def validation_channel_scale(runs: list[RunData]) -> np.ndarray:
    samples = np.concatenate([run.x for run in runs], axis=0)
    scale = samples.std(axis=0)
    return np.where(scale < 1e-6, 1.0, scale)


def control_candidates(
    runs: list[RunData], events: pd.DataFrame, geometry: Geometry,
    throttle_index: int, amplitude_threshold: float, stability_threshold: float,
    channel_scale: np.ndarray,
) -> list[dict]:
    event_samples_by_run: dict[str, list[int]] = {}
    for row in events.itertuples(index=False):
        event_samples_by_run.setdefault(row.run_id, []).append(int(row.event_sample))

    candidates = []
    first_final = (geometry.chunk_length - 1) * geometry.stride_samples
    for run in runs:
        throttle = run.x[:, throttle_index]
        for final_start in range(
            first_final,
            len(throttle) - geometry.window_samples + 1,
            geometry.stride_samples,
        ):
            final_window = throttle[final_start : final_start + geometry.window_samples]
            previous_start = final_start - geometry.stride_samples
            previous_window = throttle[
                previous_start : previous_start + geometry.window_samples
            ]
            change = float(final_window.mean() - previous_window.mean())
            if abs(change) > 0.25 * amplitude_threshold:
                continue
            if float(final_window.std()) > stability_threshold:
                continue
            if any(
                abs(final_start - event_sample) < geometry.window_samples
                for event_sample in event_samples_by_run.get(run.run_id, [])
            ):
                continue
            time_sec = float(run.elapsed_sec[final_start])
            candidates.append(
                {
                    "run": run,
                    "final_start": final_start,
                    "time_sec": time_sec,
                    "regime": regime_at(run.boundary, time_sec),
                    "throttle_mean": float(final_window.mean()),
                    "throttle_change": change,
                    "feature": history_feature(run, final_start, geometry, channel_scale),
                }
            )
    return candidates


def match_pairs(
    events: pd.DataFrame, runs: list[RunData], candidates: list[dict],
    geometry: Geometry, throttle_index: int, egt_index: int,
    amplitude_threshold: float, channel_scale: np.ndarray,
    allow_cross_run: bool,
) -> pd.DataFrame:
    run_by_id = {run.run_id: run for run in runs}
    proposals = []
    for event in events.itertuples(index=False):
        factual = run_by_id[event.run_id]
        event_feature = history_feature(
            factual, int(event.event_sample), geometry, channel_scale
        )
        factual_chunk = extract_chunk(factual, int(event.event_sample), geometry)
        factual_throttle = float(factual_chunk[-1, :, throttle_index].mean())
        factual_egt = float(factual_chunk[-1, :, egt_index].mean())
        compatible = []
        for control in candidates:
            same_run = control["run"].run_id == event.run_id
            if not same_run and not allow_cross_run:
                continue
            if control["regime"] != event.pre_regime:
                continue
            contrast = factual_throttle - control["throttle_mean"]
            if event.direction == "increase" and contrast < 0.5 * amplitude_threshold:
                continue
            if event.direction == "decrease" and contrast > -0.5 * amplitude_threshold:
                continue
            distance = float(np.sqrt(np.mean((event_feature - control["feature"]) ** 2)))
            compatible.append((not same_run, distance, control, contrast))
        if not compatible:
            continue
        _, distance, control, contrast = min(compatible, key=lambda value: (value[0], value[1]))
        control_chunk = extract_chunk(control["run"], control["final_start"], geometry)
        proposals.append(
            {
                "event_id": event.event_id,
                "direction": event.direction,
                "pre_regime": event.pre_regime,
                "factual_run_id": event.run_id,
                "factual_final_start": int(event.event_sample),
                "factual_time_sec": float(event.event_time_sec),
                "control_run_id": control["run"].run_id,
                "control_final_start": int(control["final_start"]),
                "control_time_sec": float(control["time_sec"]),
                "same_run": control["run"].run_id == event.run_id,
                "match_distance": distance,
                "factual_throttle_mean": factual_throttle,
                "control_throttle_mean": control["throttle_mean"],
                "throttle_contrast": contrast,
                "factual_egt_mean": factual_egt,
                "control_egt_mean": float(control_chunk[-1, :, egt_index].mean()),
            }
        )
    if not proposals:
        return pd.DataFrame()
    return pd.DataFrame(proposals).sort_values(
        ["match_distance", "event_id"], ignore_index=True
    )


def plot_pair(
    pair: pd.Series, run_by_id: dict[str, RunData], geometry: Geometry,
    throttle_index: int, egt_index: int, output_path: Path,
) -> plt.Figure:
    factual = extract_chunk(
        run_by_id[pair["factual_run_id"]], int(pair["factual_final_start"]), geometry
    )
    control = extract_chunk(
        run_by_id[pair["control_run_id"]], int(pair["control_final_start"]), geometry
    )
    x = np.arange(geometry.chunk_length * geometry.window_samples) / geometry.sample_rate_hz
    intervention_start = (geometry.chunk_length - 1) * geometry.window_seconds
    fig, axes = plt.subplots(2, 2, figsize=(13, 6.8), sharex=True, sharey="row")
    columns = (("Observed transition", factual), ("Continued-regime baseline", control))
    rows = (("Throttle", throttle_index, "HirthThrottleP"), ("EGT", egt_index, "EGTp"))
    for column, (column_title, chunk) in enumerate(columns):
        for row, (label, channel_index, unit_label) in enumerate(rows):
            axis = axes[row, column]
            axis.plot(x, chunk[:, :, channel_index].reshape(-1), linewidth=1.2)
            axis.axvspan(intervention_start, x[-1], color="#f59e0b", alpha=0.14)
            for boundary in range(1, geometry.chunk_length):
                axis.axvline(boundary * geometry.window_seconds, color="0.75", linewidth=0.6)
            axis.set_ylabel(unit_label)
            axis.grid(alpha=0.2)
            if row == 0:
                axis.set_title(column_title)
            if row == 1:
                axis.set_xlabel("Seconds within eight-window chunk")
    fig.suptitle(
        f"{pair['direction']} | {pair['pre_regime']} | "
        f"match={pair['match_distance']:.3f} | "
        f"throttle contrast={pair['throttle_contrast']:.2f}\n"
        f"factual: {pair['factual_run_id']} @ {pair['factual_time_sec']:.1f}s | "
        f"baseline: {pair['control_run_id']} @ {pair['control_time_sec']:.1f}s",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(output_path, dpi=160)
    return fig


def main() -> None:
    args = parse_args()
    checkpoint_path = args.checkpoint if args.checkpoint.is_absolute() else args.run_dir / args.checkpoint
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    saved, geometry, channels = load_saved_setup(load_checkpoint_config(checkpoint))
    data_dir = Path(saved["data_dir"])
    boundaries_path = Path(saved["boundaries_csv"])
    boundaries = load_boundaries(boundaries_path)
    calibration_runs = load_runs(
        data_dir, args.calibration_split, boundaries, geometry, channels
    )
    evaluation_runs = load_runs(data_dir, args.split, boundaries, geometry, channels)
    throttle_index = channels.index(THROTTLE_CHANNEL)
    egt_index = channels.index(EGT_CHANNEL)
    side_samples = max(2, int(round(args.detector_seconds * geometry.sample_rate_hz)))
    amplitude_threshold, stability_threshold = calibrate_detector(
        calibration_runs,
        throttle_index,
        side_samples,
        args.event_quantile,
        args.stability_quantile,
    )
    min_separation_samples = max(
        1, int(round(args.min_event_separation_seconds * geometry.sample_rate_hz))
    )
    events = detect_events(
        evaluation_runs,
        geometry,
        throttle_index,
        side_samples,
        amplitude_threshold,
        stability_threshold,
        min_separation_samples,
    )
    if events.empty:
        raise RuntimeError("No qualifying throttle transitions were detected")

    channel_scale = validation_channel_scale(calibration_runs)
    controls = control_candidates(
        evaluation_runs,
        events,
        geometry,
        throttle_index,
        amplitude_threshold,
        stability_threshold,
        channel_scale,
    )
    pairs = match_pairs(
        events,
        evaluation_runs,
        controls,
        geometry,
        throttle_index,
        egt_index,
        amplitude_threshold,
        channel_scale,
        args.allow_cross_run_controls,
    )
    if pairs.empty:
        raise RuntimeError(
            "No transition/baseline pairs were found; use --allow-cross-run-controls "
            "or relax detector settings"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = args.output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    events.to_csv(args.output_dir / "throttle_transition_events.csv", index=False)
    pairs.to_csv(args.output_dir / "transition_control_pairs.csv", index=False)

    selected = pairs.head(args.max_plots).copy()
    selected.insert(
        0,
        "plot_file",
        [f"plots/pair_{index:02d}.png" for index in range(1, len(selected) + 1)],
    )
    selected["manual_keep"] = ""
    selected["manual_notes"] = ""
    selected.to_csv(args.output_dir / "plotted_pairs_for_review.csv", index=False)
    run_by_id = {run.run_id: run for run in evaluation_runs}
    pdf_path = args.output_dir / "transition_control_pairs.pdf"
    with PdfPages(pdf_path) as pdf:
        for plot_index, (_, pair) in enumerate(selected.iterrows(), start=1):
            image_path = plot_dir / f"pair_{plot_index:02d}.png"
            figure = plot_pair(
                pair, run_by_id, geometry, throttle_index, egt_index, image_path
            )
            pdf.savefig(figure)
            plt.close(figure)

    manifest = {
        "source_run_dir": str(args.run_dir.resolve()),
        "source_graph_config": saved["graph_path"],
        "split": args.split,
        "calibration_split": args.calibration_split,
        "seed": args.seed,
        "sample_rate_hz": geometry.sample_rate_hz,
        "window_seconds": geometry.window_seconds,
        "stride_seconds": geometry.stride_seconds,
        "chunk_length": geometry.chunk_length,
        "detector_seconds": args.detector_seconds,
        "event_quantile": args.event_quantile,
        "stability_quantile": args.stability_quantile,
        "amplitude_threshold": amplitude_threshold,
        "stability_threshold": stability_threshold,
        "min_event_separation_seconds": args.min_event_separation_seconds,
        "allow_cross_run_controls": args.allow_cross_run_controls,
        "detected_events": int(len(events)),
        "matched_pairs": int(len(pairs)),
        "plotted_pairs": int(len(selected)),
        "egt_used_for_event_detection": False,
        "pre_event_egt_used_for_matching": True,
        "final_window_egt_used_for_matching": False,
    }
    with (args.output_dir / "manifest.json").open("w") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")

    print(json.dumps(manifest, indent=2))
    print(f"[pairs] {args.output_dir / 'transition_control_pairs.csv'}")
    print(f"[plots] {plot_dir}")
    print(f"[pdf] {pdf_path}")


if __name__ == "__main__":
    main()
