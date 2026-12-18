#!/usr/bin/env python3
"""Run the fixed RQ2 protocol over all structured-graph checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-dir", type=Path, default=Path("outputs/experiments"))
    parser.add_argument("--run-pattern", default="new_graph_fb0_r??_src*")
    parser.add_argument("--expected-runs", type=int, default=36)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/RQ2/batches"))
    parser.add_argument("--checkpoint", default="checkpoint_best_streaming_crps.pt")
    parser.add_argument("--gpus", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--workers-per-gpu", type=int, default=18)
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--threshold-percentiles", nargs="+", type=float, default=[95, 99])
    parser.add_argument("--episodes-per-file", type=int, default=5)
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--wandb-group", default="")
    return parser.parse_args()


def run_one(run_dir: Path, gpu: int, args: argparse.Namespace, batch_dir: Path) -> tuple[str, int]:
    result_dir = batch_dir / "results" / run_dir.name
    log_path = batch_dir / "logs" / f"{run_dir.name}.log"
    command = [
        sys.executable, "-m", "RQ2.common",
        "--checkpoint", str(run_dir / args.checkpoint),
        "--output-dir", str(result_dir),
        "--device", "cuda:0",
        "--seeds", *map(str, args.seeds),
        "--num-samples", str(args.num_samples),
        "--episodes-per-file", str(args.episodes_per_file),
        "--threshold-percentiles", *map(str, args.threshold_percentiles),
        "--experiment", "persistence",
        "--wandb-mode", args.wandb_mode,
    ]
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
    environment["WANDB_RUN_GROUP"] = args.wandb_group
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[name] = "2"
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=environment, check=False)
    return run_dir.name, result.returncode


def write_summary(runs: list[Path], batch_dir: Path) -> Path:
    rows: list[dict] = []
    for run in runs:
        path = batch_dir / "results" / run.name / "persistence_aggregate.json"
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as handle:
            for row in json.load(handle):
                rows.append({"source_run": run.name, **row})
    output = batch_dir / "batch_summary.csv"
    if rows:
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return output


def main() -> None:
    args = parse_args()
    runs = sorted(path for path in args.experiments_dir.glob(args.run_pattern) if path.is_dir())
    if len(runs) != args.expected_runs:
        raise RuntimeError(f"Expected {args.expected_runs} runs, found {len(runs)}")
    if not args.gpus or args.workers_per_gpu < 1:
        raise ValueError("At least one GPU and one worker per GPU are required")
    for run in runs:
        if not (run / args.checkpoint).is_file():
            raise FileNotFoundError(run / args.checkpoint)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.wandb_group = args.wandb_group or f"rq2_all36_{timestamp}"
    batch_dir = args.output_root / args.wandb_group
    (batch_dir / "logs").mkdir(parents=True)
    (batch_dir / "results").mkdir()
    assignments = {run.name: args.gpus[index % len(args.gpus)] for index, run in enumerate(runs)}
    manifest = {
        "group": args.wandb_group,
        "runs": [run.name for run in runs],
        "gpu_assignments": assignments,
        "num_samples": args.num_samples,
        "seeds": args.seeds,
        "threshold_percentiles": args.threshold_percentiles,
        "persistence": [1, 2, 5, 10],
        "episodes_per_file": args.episodes_per_file,
        "wandb_project": "rq2_wr_icm_flow_new_graph",
    }
    (batch_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[RQ2 batch] group={args.wandb_group} runs={len(runs)} workers={len(runs)}", flush=True)

    failures: list[str] = []
    max_workers = min(len(runs), len(args.gpus) * args.workers_per_gpu)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(run_one, run, assignments[run.name], args, batch_dir): run
            for run in runs
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            name, returncode = future.result()
            status = "complete" if returncode == 0 else f"failed({returncode})"
            print(f"[RQ2 batch] {completed}/{len(runs)} {name}: {status}", flush=True)
            if returncode:
                failures.append(name)

    summary = write_summary(runs, batch_dir)
    print(f"[RQ2 batch] summary={summary}", flush=True)
    if failures:
        raise RuntimeError(f"RQ2 failures: {', '.join(failures)}")


if __name__ == "__main__":
    main()
