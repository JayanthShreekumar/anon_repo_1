#!/usr/bin/env python3
"""Prepare matched pairs when needed, then run the RQ3 evaluation."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from RQ3.prepare_pairs import DEFAULT_OUTPUT_DIR, DEFAULT_RUN_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--pair-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--pairs-csv", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--checkpoint", default="checkpoint_best_streaming_crps.pt")
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--max-plots", type=int, default=0)
    parser.add_argument("--pair-review-plots", type=int, default=30)
    parser.add_argument("--device", default=None)
    parser.add_argument("--refresh-pairs", action="store_true")
    parser.add_argument("--require-reviewed", action="store_true")
    parser.add_argument(
        "--wandb-mode",
        choices=("online", "offline", "disabled"),
        default="online",
    )
    parser.add_argument("--wandb-project", default="rq3_wr_icm_flow_new_graph")
    parser.add_argument("--wandb-entity", default="")
    parser.add_argument("--wandb-run-name", default="")
    parser.add_argument("--wandb-group", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    complete_pairs_csv = args.pair_dir / "transition_control_pairs.csv"
    review_pairs_csv = args.pair_dir / "plotted_pairs_for_review.csv"
    if args.refresh_pairs or not complete_pairs_csv.exists():
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("prepare_pairs.py")),
                "--run-dir",
                str(args.run_dir),
                "--checkpoint",
                args.checkpoint,
                "--output-dir",
                str(args.pair_dir),
                "--max-plots",
                str(args.pair_review_plots),
                "--seed",
                str(args.seed),
            ],
            check=True,
        )
    else:
        print(f"[RQ3] preserving existing pair files in: {args.pair_dir}", flush=True)

    pairs_csv = args.pairs_csv
    if pairs_csv is None:
        pairs_csv = review_pairs_csv if args.require_reviewed else complete_pairs_csv

    command = [
        sys.executable,
        str(Path(__file__).with_name("evaluate_counterfactuals.py")),
        "--run-dir",
        str(args.run_dir),
        "--checkpoint",
        args.checkpoint,
        "--pairs-csv",
        str(pairs_csv),
        "--num-samples",
        str(args.num_samples),
        "--seed",
        str(args.seed),
        "--bootstrap-replicates",
        str(args.bootstrap_replicates),
        "--max-pairs",
        str(args.max_pairs),
        "--max-plots",
        str(args.max_plots),
        "--wandb-mode",
        args.wandb_mode,
        "--wandb-project",
        args.wandb_project,
    ]
    if args.output_dir is not None:
        command.extend(("--output-dir", str(args.output_dir)))
    if args.device is not None:
        command.extend(("--device", args.device))
    if args.wandb_entity:
        command.extend(("--wandb-entity", args.wandb_entity))
    if args.wandb_run_name:
        command.extend(("--wandb-run-name", args.wandb_run_name))
    if args.wandb_group:
        command.extend(("--wandb-group", args.wandb_group))
    if args.require_reviewed:
        command.append("--require-reviewed")
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
