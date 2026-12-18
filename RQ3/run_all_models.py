#!/usr/bin/env python3
"""Run the fixed RQ3 evaluation over every trained structured-graph model."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.checkpointing import load_checkpoint_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-dir", type=Path, default=Path("outputs/experiments"))
    parser.add_argument("--run-pattern", default="new_graph_fb0_r*_src*")
    parser.add_argument("--expected-runs", type=int, default=36)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/RQ3"))
    parser.add_argument("--pair-root", type=Path, default=Path("outputs/RQ3/pair_sets"))
    parser.add_argument("--checkpoint", default="checkpoint_best_streaming_crps.pt")
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--max-plots", type=int, default=0)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--threads-per-worker", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--wandb-project", default="rq3_wr_icm_flow_new_graph")
    parser.add_argument("--wandb-entity", default="")
    parser.add_argument("--wandb-group", default="")
    return parser.parse_args()


def evaluate_one(
    run_dir: Path,
    pairs_csv: Path,
    args: argparse.Namespace,
    batch_dir: Path,
    group: str,
) -> tuple[str, int, Path]:
    output_dir = args.output_root / f"{run_dir.name}_counterfactuals"
    log_path = batch_dir / f"{run_dir.name}.log"
    command = [
        sys.executable,
        str(Path(__file__).with_name("evaluate_counterfactuals.py")),
        "--run-dir",
        str(run_dir),
        "--checkpoint",
        args.checkpoint,
        "--pairs-csv",
        str(pairs_csv),
        "--output-dir",
        str(output_dir),
        "--num-samples",
        str(args.num_samples),
        "--seed",
        str(args.seed),
        "--bootstrap-replicates",
        str(args.bootstrap_replicates),
        "--max-plots",
        str(args.max_plots),
        "--device",
        args.device,
        "--wandb-mode",
        args.wandb_mode,
        "--wandb-project",
        args.wandb_project,
        "--wandb-group",
        group,
        "--wandb-run-name",
        f"{run_dir.name}_rq3_all36",
        "--wandb-progress-every",
        "50",
    ]
    if args.wandb_entity:
        command.extend(("--wandb-entity", args.wandb_entity))

    environment = os.environ.copy()
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[variable] = str(args.threads_per_worker)
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=environment,
            check=False,
        )
    return run_dir.name, result.returncode, log_path


def geometry_key(run_dir: Path, checkpoint: str) -> tuple[float, float, float, int]:
    saved = load_checkpoint_config(torch.load(run_dir / checkpoint, map_location="cpu", weights_only=True))
    return (
        saved.sample_rate_hz,
        saved.window_seconds,
        saved.stride_seconds,
        saved.chunk_length,
    )


def geometry_name(key: tuple[float, float, float, int]) -> str:
    rate, window, stride, chunks = key
    clean = lambda value: f"{value:g}".replace(".", "p")
    return f"hz{clean(rate)}_w{clean(window)}_s{clean(stride)}_k{chunks}"


def prepare_pair_sets(
    groups: dict[tuple[float, float, float, int], list[Path]],
    args: argparse.Namespace,
    batch_dir: Path,
) -> dict[tuple[float, float, float, int], Path]:
    pair_files: dict[tuple[float, float, float, int], Path] = {}
    for key, runs in sorted(groups.items()):
        name = geometry_name(key)
        pair_dir = args.pair_root / name
        pair_csv = pair_dir / "transition_control_pairs.csv"
        if not pair_csv.is_file():
            pair_dir.mkdir(parents=True, exist_ok=True)
            command = [
                sys.executable,
                str(Path(__file__).with_name("prepare_pairs.py")),
                "--run-dir",
                str(runs[0]),
                "--checkpoint",
                args.checkpoint,
                "--output-dir",
                str(pair_dir),
                "--max-plots",
                "0",
                "--seed",
                str(args.seed),
            ]
            log_path = batch_dir / f"prepare_{name}.log"
            with log_path.open("w", encoding="utf-8") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        pair_files[key] = pair_csv
        with pair_csv.open(encoding="utf-8") as handle:
            pair_count = max(sum(1 for _ in handle) - 1, 0)
        print(f"[RQ3 batch] pairs {name}: {pair_count}", flush=True)
    return pair_files


def write_batch_summary(runs: list[Path], output_root: Path, batch_dir: Path) -> Path:
    rows: list[dict[str, object]] = []
    metric_names: set[str] = set()
    url_pattern = re.compile(r"https://wandb\.ai/[^\s]+/runs/[a-zA-Z0-9]+")
    for run_dir in runs:
        result_dir = output_root / f"{run_dir.name}_counterfactuals"
        summary_path = result_dir / "summary.json"
        with summary_path.open(encoding="utf-8") as handle:
            summary = json.load(handle)
        row: dict[str, object] = {"source_run": run_dir.name}
        for metric, values in summary["aggregate"].items():
            metric_names.add(metric)
            row[metric] = values["estimate"]
            row[f"{metric}_ci95_low"] = values["ci95_low"]
            row[f"{metric}_ci95_high"] = values["ci95_high"]
        log_text = (batch_dir / f"{run_dir.name}.log").read_text(encoding="utf-8")
        urls = url_pattern.findall(log_text)
        row["wandb_url"] = urls[-1] if urls else ""
        rows.append(row)

    columns = ["source_run", "wandb_url"]
    for metric in sorted(metric_names):
        columns.extend((metric, f"{metric}_ci95_low", f"{metric}_ci95_high"))
    path = batch_dir / "batch_summary.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return path


def main() -> None:
    args = parse_args()
    runs = sorted(path for path in args.experiments_dir.glob(args.run_pattern) if path.is_dir())
    if len(runs) != args.expected_runs:
        raise RuntimeError(f"Expected {args.expected_runs} runs, found {len(runs)}")
    missing = [run / args.checkpoint for run in runs if not (run / args.checkpoint).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing checkpoints: {missing}")
    if args.max_workers < 1 or args.threads_per_worker < 1:
        raise ValueError("Worker counts must be positive")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    group = args.wandb_group or f"rq3_all36_{timestamp}"
    batch_dir = args.output_root / "batches" / group
    batch_dir.mkdir(parents=True, exist_ok=False)
    geometry_groups: dict[tuple[float, float, float, int], list[Path]] = {}
    for run in runs:
        geometry_groups.setdefault(geometry_key(run, args.checkpoint), []).append(run)
    pair_files = prepare_pair_sets(geometry_groups, args, batch_dir)
    manifest = {
        "group": group,
        "runs": [run.name for run in runs],
        "pair_sets": {
            geometry_name(key): {
                "pairs_csv": str(pair_files[key].resolve()),
                "runs": [run.name for run in group_runs],
            }
            for key, group_runs in sorted(geometry_groups.items())
        },
        "num_samples": args.num_samples,
        "seed": args.seed,
        "bootstrap_replicates": args.bootstrap_replicates,
        "max_plots": args.max_plots,
        "wandb_project": args.wandb_project,
    }
    (batch_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[RQ3 batch] group={group} runs={len(runs)} workers={args.max_workers}", flush=True)

    failures: list[tuple[str, Path]] = []
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {
            executor.submit(
                evaluate_one,
                run,
                pair_files[key],
                args,
                batch_dir,
                group,
            ): run
            for key, grouped_runs in geometry_groups.items()
            for run in grouped_runs
        }
        completed = 0
        for future in as_completed(futures):
            name, returncode, log_path = future.result()
            completed += 1
            status = "complete" if returncode == 0 else f"failed({returncode})"
            print(f"[RQ3 batch] {completed}/{len(runs)} {name}: {status}", flush=True)
            if returncode != 0:
                failures.append((name, log_path))

    if failures:
        details = ", ".join(f"{name} ({path})" for name, path in failures)
        raise RuntimeError(f"RQ3 batch failures: {details}")
    summary_path = write_batch_summary(runs, args.output_root, batch_dir)
    print(f"[RQ3 batch] summary={summary_path}", flush=True)


if __name__ == "__main__":
    main()
