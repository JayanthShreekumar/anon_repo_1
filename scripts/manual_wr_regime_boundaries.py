#!/usr/bin/env python3
"""Manual RPM-threshold regime splitter for WR telemetry.

This intentionally avoids clustering. For each 2 Hz log:

1. Find the first upward raw RPM crossing over an RPM threshold.
2. Set takeoff boundaries around that rise.
3. Find the last downward raw RPM crossing below the RPM threshold.
4. Set landing boundaries around that drop. If no downward crossing exists,
   do not invent a landing segment; keep the rest of the run as cruise.

The resulting five regimes are:

taxi_out, takeoff, cruise, landing, taxi_in.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch


SAMPLE_RATE_HZ = 2.0

# Raw telemetry columns used by the rule. The aliases make the boundary logic
# easier to read while preserving the exact data-file column names.
SIGNAL_COLUMNS = {
    "throttle": "HirthThrottleP",
    "rpm": "RPMport",
    "fuel_rate": "HirthFuelRateP",
    "egt": "EGTp",
    "air_temp": "AirTemp1",
}

# Signals plotted for visual QA of the regime boundaries.
PLOT_SIGNALS = [
    ("HirthThrottleP", "Throttle P", "#2563eb"),
    ("RPMport", "RPM port", "#111827"),
    ("HirthFuelRateP", "Fuel rate P", "#7c3aed"),
    ("EGTp", "EGT p", "#dc2626"),
    ("AirTemp1", "Air temp 1", "#0891b2"),
]

REGIME_COLORS = {
    "taxi_out": "#8a8f98",
    "takeoff": "#f28e2b",
    "cruise": "#59a14f",
    "landing": "#e15759",
    "taxi_in": "#9ca3af",
}


def parse_args() -> argparse.Namespace:
    """Parse command-line options for boundary detection and plotting."""

    parser = argparse.ArgumentParser(
        description="Split WR logs into taxi/takeoff/cruise/landing/taxi by manual RPM threshold crossings."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("./datasets/wr_data"),
        help="Directory containing telemetry .txt files or train/val/test subdirs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/manual_regimes"),
        help="Directory for boundary CSVs and plots.",
    )
    parser.add_argument(
        "--boundary-pad-seconds",
        type=float,
        default=60.0,
        help="Seconds before/after the detected rise/drop used as regime boundaries.",
    )
    parser.add_argument(
        "--rpm-threshold",
        type=float,
        default=1000.0,
        help="RPM threshold for takeoff upward crossing and landing downward crossing.",
    )
    parser.add_argument(
        "--min-cruise-seconds",
        type=float,
        default=120.0,
        help="Ignore landing drops too close to the takeoff window.",
    )
    parser.add_argument(
        "--max-plots",
        type=int,
        default=0,
        help="Maximum number of QA plots to save. Use 0 to plot every run.",
    )
    parser.add_argument(
        "--plot-run",
        action="append",
        default=[],
        help="Substring of run filename to plot. May be supplied more than once.",
    )
    return parser.parse_args()


def split_name(path: Path, data_dir: Path) -> str:
    """Infer train/val/test split from the directory containing the log."""

    rel = path.relative_to(data_dir)
    if len(rel.parts) > 1 and rel.parts[0] in {"train", "val", "test", "raw"}:
        return rel.parts[0]
    return "all"


def read_log(path: Path, data_dir: Path) -> pd.DataFrame:
    """Read one telemetry log and add elapsed time plus numeric signal aliases."""

    df = pd.read_csv(path, sep=r"\s+", skip_blank_lines=True)
    missing = [column for column in SIGNAL_COLUMNS.values() if column not in df]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")

    df["run_id"] = path.stem
    df["split"] = split_name(path, data_dir)

    # The logs usually contain UTC date/time columns. If any timestamp cannot be
    # parsed, fall back to a simple 2 Hz elapsed-time axis.
    timestamp = pd.to_datetime(
        df["Date(UTC)"].astype(str) + " " + df["Time(UTC)"].astype(str),
        utc=True,
        errors="coerce",
    )
    if timestamp.notna().all():
        df["timestamp"] = timestamp
        df["elapsed_sec"] = (timestamp - timestamp.iloc[0]).dt.total_seconds()
    else:
        df["timestamp"] = pd.NaT
        df["elapsed_sec"] = np.arange(len(df), dtype=float) / SAMPLE_RATE_HZ

    # Convert required signals to numeric. Interpolation prevents NaNs from
    # creating false threshold-crossing gaps while keeping the actual threshold
    # rule on the raw signal scale.
    for _, raw_column in SIGNAL_COLUMNS.items():
        df[raw_column] = pd.to_numeric(df[raw_column], errors="coerce")
        df[raw_column] = df[raw_column].astype(float).interpolate(limit_direction="both")

    # Add readable aliases such as `egt` in addition to the raw telemetry column
    # names. This keeps later detection code independent of long names.
    for alias, raw_column in SIGNAL_COLUMNS.items():
        df[alias] = df[raw_column]
    return df


def first_upward_crossing(signal: pd.Series, threshold: float) -> int | None:
    """Return first index where the signal crosses from below to above threshold."""

    previous = signal.shift(1)
    candidates = np.flatnonzero(((previous < threshold) & (signal >= threshold)).fillna(False).to_numpy())
    if len(candidates) == 0:
        return None
    return int(candidates[0])


def last_downward_crossing(signal: pd.Series, threshold: float, min_index: int) -> int | None:
    """Return last index after min_index where the signal drops below threshold."""

    previous = signal.shift(1)
    candidates = np.flatnonzero(
        ((previous >= threshold) & (signal < threshold)).fillna(False).to_numpy()
        & (np.arange(len(signal)) >= min_index)
    )
    if len(candidates) == 0:
        return None
    return int(candidates[-1])


def clamp_index(index: int, n_rows: int) -> int:
    """Clamp an integer index into the valid row range."""

    return int(min(max(index, 0), n_rows - 1))


def nearest_time_index(elapsed_sec: pd.Series, target_sec: float) -> int:
    """Find the row index nearest to a requested elapsed time."""

    elapsed = elapsed_sec.to_numpy(dtype=float)
    if target_sec <= elapsed[0]:
        return 0
    if target_sec >= elapsed[-1]:
        return len(elapsed) - 1
    right = int(np.searchsorted(elapsed, target_sec, side="left"))
    left = max(0, right - 1)
    if abs(elapsed[right] - target_sec) < abs(elapsed[left] - target_sec):
        return right
    return left


def detect_boundaries(
    df: pd.DataFrame,
    pad_seconds: float,
    rpm_threshold: float,
    min_cruise_seconds: float,
) -> dict[str, int | str | float | bool]:
    """Detect four regime boundaries from raw RPM.

    The rule uses the first upward RPM crossing as the takeoff event and the
    last downward crossing as the landing event. Boundaries are padded around
    those events to create taxi/takeoff/cruise/landing/taxi spans. If the RPM
    never drops below the threshold after takeoff, there is no landing/taxi_in
    segment; all samples after takeoff remain cruise.
    """

    n_rows = len(df)
    rpm = df["rpm"]
    elapsed = df["elapsed_sec"]

    # If RPM never crosses the threshold upward, use the steepest positive RPM
    # change as a fallback and mark it in the output CSV for review.
    rise_idx = first_upward_crossing(rpm, rpm_threshold)
    if rise_idx is None:
        rise_idx = int(rpm.diff().fillna(0.0).idxmax())
        rise_fallback = True
    else:
        rise_fallback = False

    rise_sec = float(elapsed.iloc[rise_idx])
    b1 = nearest_time_index(elapsed, rise_sec - pad_seconds)
    b2 = nearest_time_index(elapsed, rise_sec + pad_seconds)

    # Avoid selecting a landing event inside the takeoff window by requiring a
    # minimum cruise duration after the padded takeoff end.
    earliest_drop = nearest_time_index(elapsed, float(elapsed.iloc[b2]) + min_cruise_seconds)
    drop_idx = last_downward_crossing(rpm, rpm_threshold, earliest_drop)
    if drop_idx is None:
        # Do not fabricate a landing from the steepest RPM drop. If the run
        # never comes back below the RPM threshold, the ending remains cruise.
        # The boundary seconds are placed just beyond the final sample so the
        # dataloader's existing `< boundary_3_sec` cruise rule labels every
        # post-takeoff sample as cruise.
        duration_sec = float(elapsed.iloc[-1])
        sentinel_sec = duration_sec + (1.0 / SAMPLE_RATE_HZ)
        b3 = n_rows
        b4 = n_rows
        drop_sec = np.nan
        drop_fallback = False
        landing_detected = False
    else:
        landing_detected = True
        drop_fallback = False
        drop_sec = float(elapsed.iloc[drop_idx])
        b3 = nearest_time_index(elapsed, drop_sec - pad_seconds)
        b4 = nearest_time_index(elapsed, drop_sec + pad_seconds)

        # Enforce monotonic boundaries even on short or unusual runs.
        if b3 <= b2:
            b3 = min(n_rows - 1, b2 + 1)
        if b4 <= b3:
            b4 = min(n_rows - 1, b3 + 1)
        sentinel_sec = None

    return {
        "rise_idx": rise_idx,
        "drop_idx": -1 if drop_idx is None else drop_idx,
        "boundary_1_idx": b1,
        "boundary_2_idx": b2,
        "boundary_3_idx": b3,
        "boundary_4_idx": b4,
        "rise_sec": rise_sec,
        "drop_sec": drop_sec,
        "boundary_1_sec": float(df["elapsed_sec"].iloc[b1]),
        "boundary_2_sec": float(df["elapsed_sec"].iloc[b2]),
        "boundary_3_sec": sentinel_sec if sentinel_sec is not None else float(df["elapsed_sec"].iloc[b3]),
        "boundary_4_sec": sentinel_sec if sentinel_sec is not None else float(df["elapsed_sec"].iloc[b4]),
        "rise_fallback": rise_fallback,
        "drop_fallback": drop_fallback,
        "landing_detected": landing_detected,
        "rpm_threshold": rpm_threshold,
    }


def assign_regime(row_index: int, boundaries: dict[str, int | str | float | bool]) -> str:
    """Assign one raw row to a regime using boundary indices."""

    b1 = int(boundaries["boundary_1_idx"])
    b2 = int(boundaries["boundary_2_idx"])
    b3 = int(boundaries["boundary_3_idx"])
    b4 = int(boundaries["boundary_4_idx"])
    if not bool(boundaries.get("landing_detected", True)):
        if row_index < b1:
            return "taxi_out"
        if row_index < b2:
            return "takeoff"
        return "cruise"
    if row_index < b1:
        return "taxi_out"
    if row_index < b2:
        return "takeoff"
    if row_index < b3:
        return "cruise"
    if row_index < b4:
        return "landing"
    return "taxi_in"


def make_sample_labels(df: pd.DataFrame, boundaries: dict[str, int | str | float | bool]) -> pd.DataFrame:
    """Create one label row per telemetry sample for diagnostics or reuse."""

    data = {
        "run_id": df["run_id"],
        "split": df["split"],
        "elapsed_sec": df["elapsed_sec"],
        "timestamp": df["timestamp"],
    }
    for _, raw_column in SIGNAL_COLUMNS.items():
        data[raw_column] = df[raw_column]
    labels = pd.DataFrame(data)
    # This per-row list is acceptable here because the script is offline data
    # preparation and the explicit labels make the CSV easy to inspect.
    labels["regime"] = [assign_regime(i, boundaries) for i in range(len(df))]
    return labels


def boundary_summary(path: Path, df: pd.DataFrame, boundaries: dict[str, int | str | float | bool]) -> dict:
    """Pack run metadata and detected boundaries into one CSV row."""

    row = {
        "file": str(path),
        "run_id": path.stem,
        "split": str(df["split"].iloc[0]),
        "n_samples": len(df),
        "duration_sec": float(df["elapsed_sec"].iloc[-1]),
    }
    row.update(boundaries)
    return row


def plot_run(df: pd.DataFrame, boundaries: dict[str, int | str | float | bool], output_dir: Path) -> Path:
    """Save a multi-panel plot for visual inspection of detected regimes."""

    run_id = str(df["run_id"].iloc[0])
    # Regime spans are drawn first as translucent backgrounds behind each signal.
    duration_sec = float(df["elapsed_sec"].iloc[-1])
    if bool(boundaries.get("landing_detected", True)):
        spans = [
            (0.0, float(boundaries["boundary_1_sec"]), "taxi_out"),
            (float(boundaries["boundary_1_sec"]), float(boundaries["boundary_2_sec"]), "takeoff"),
            (float(boundaries["boundary_2_sec"]), float(boundaries["boundary_3_sec"]), "cruise"),
            (float(boundaries["boundary_3_sec"]), float(boundaries["boundary_4_sec"]), "landing"),
            (float(boundaries["boundary_4_sec"]), duration_sec, "taxi_in"),
        ]
    else:
        spans = [
            (0.0, float(boundaries["boundary_1_sec"]), "taxi_out"),
            (float(boundaries["boundary_1_sec"]), float(boundaries["boundary_2_sec"]), "takeoff"),
            (float(boundaries["boundary_2_sec"]), duration_sec, "cruise"),
        ]

    fig, axes = plt.subplots(len(PLOT_SIGNALS), 1, figsize=(15, 12), sharex=True)
    for ax in axes:
        for start, end, regime in spans:
            ax.axvspan(start, end, color=REGIME_COLORS[regime], alpha=0.18, linewidth=0)
        ax.axvline(float(boundaries["rise_sec"]), color="#f97316", lw=1.2, ls="--")
        if bool(boundaries.get("landing_detected", True)):
            ax.axvline(float(boundaries["drop_sec"]), color="#dc2626", lw=1.2, ls="--")
        ax.grid(True, alpha=0.25)

    # Plot the same raw/interpolated signals used by the threshold rule so the
    # figure is a direct audit of the detected boundaries.
    for ax, (raw_column, label, color) in zip(axes, PLOT_SIGNALS):
        ax.plot(df["elapsed_sec"], df[raw_column], color=color, lw=1.1)
        if raw_column == "RPMport":
            ax.axhline(float(boundaries["rpm_threshold"]), color="#991b1b", lw=0.9, ls=":")
        ax.set_ylabel(label)
    axes[-1].set_xlabel("Elapsed seconds")

    handles = [
        Patch(facecolor=REGIME_COLORS[regime], alpha=0.35, label=regime)
        for regime in ["taxi_out", "takeoff", "cruise", "landing", "taxi_in"]
    ]
    axes[0].legend(handles=handles, loc="upper right", ncol=5, fontsize=8)
    fig.suptitle(run_id)
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    path = output_dir / f"manual_regimes_{safe_name(run_id)}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def safe_name(name: str) -> str:
    """Return a filesystem-safe version of a run id."""

    return "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in name)


def choose_plot_runs(boundaries: pd.DataFrame, requested: list[str], max_plots: int) -> list[str]:
    """Choose which runs should get QA plots."""

    runs = list(boundaries["run_id"])
    if requested:
        selected = []
        for pattern in requested:
            selected.extend([run for run in runs if pattern in run])
        selected = list(dict.fromkeys(selected))
        return selected if max_plots <= 0 else selected[:max_plots]
    return runs if max_plots <= 0 else runs[:max_plots]


def main() -> None:
    """Detect boundaries for all logs and write CSV/plot artifacts."""

    args = parse_args()
    data_dir = args.data_dir
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(data_dir.rglob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No .txt files found under {data_dir}")

    frames: dict[str, pd.DataFrame] = {}
    boundary_rows = []
    label_frames = []
    for path in files:
        # Each run is processed independently so train/val/test leakage is not
        # introduced by any cross-run threshold fitting.
        df = read_log(path, data_dir)
        boundaries = detect_boundaries(
            df=df,
            pad_seconds=args.boundary_pad_seconds,
            rpm_threshold=args.rpm_threshold,
            min_cruise_seconds=args.min_cruise_seconds,
        )
        frames[path.stem] = df
        boundary_rows.append(boundary_summary(path, df, boundaries))
        label_frames.append(make_sample_labels(df, boundaries))

    boundary_df = pd.DataFrame(boundary_rows)
    labels_df = pd.concat(label_frames, ignore_index=True)

    boundary_path = output_dir / "manual_regime_boundaries.csv"
    labels_path = output_dir / "manual_sample_regimes.csv"
    boundary_df.to_csv(boundary_path, index=False)
    labels_df.to_csv(labels_path, index=False)

    # Plotting can be limited because generating every figure is often slower
    # than writing the CSVs.
    plot_paths = []
    boundary_by_run = boundary_df.set_index("run_id").to_dict(orient="index")
    for run_id in choose_plot_runs(boundary_df, args.plot_run, args.max_plots):
        plot_paths.append(plot_run(frames[run_id], boundary_by_run[run_id], output_dir))

    print(f"[done] files read: {len(files)}")
    print(f"[done] boundaries: {boundary_path}")
    print(f"[done] sample labels: {labels_path}")
    for path in plot_paths:
        print(f"[done] plot: {path}")
    cols = [
        "run_id",
        "split",
        "boundary_1_sec",
        "boundary_2_sec",
        "boundary_3_sec",
        "boundary_4_sec",
        "rise_sec",
        "drop_sec",
        "rpm_threshold",
        "landing_detected",
        "rise_fallback",
        "drop_fallback",
    ]
    print()
    print(boundary_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
