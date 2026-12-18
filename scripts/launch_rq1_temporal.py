#!/usr/bin/env python3
"""Validate or launch a temporal-only counterpart to an existing run manifest."""

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tomllib


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.wr_scm_flow_config import load_experiment_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--campaign-dir", type=Path, required=True)
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    campaign = args.campaign_dir.resolve()
    if campaign.exists():
        raise FileExistsError(f"Refusing duplicate campaign: {campaign}")
    with args.source_manifest.open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if len(rows) != 36 or len({r["index"] for r in rows}) != 36:
        raise ValueError("Expected exactly 36 distinct source runs")
    if any(sum(r["device"] == device for r in rows) != 18
           for device in ("cuda:0", "cuda:1")):
        raise ValueError("Expected 18 source runs per GPU")

    prepared = []
    for row in rows:
        source = Path(row["config"])
        text = source.read_text()
        original = tomllib.loads(text)
        if original["loss"]["free_bits_nats"] != 0:
            raise ValueError(f"Source does not use free_bits_nats=0: {source}")
        if not original["state_space"].get("contemporaneous", True):
            raise ValueError(f"Source is already temporal-only: {source}")
        if not original["state_space"]["temporal_self_edges"]:
            raise ValueError(f"Source has no self-history: {source}")
        name = f"temporal_only_fb0_r{row['index']}_src{row['source_run_id']}"
        # Modify only the two explicitly allowed settings, preserving all others.
        if "contemporaneous" in original["state_space"]:
            text = re.sub(r"(?m)^contemporaneous\s*=\s*true\s*$",
                          "contemporaneous = false", text)
        else:
            text = text.replace("[state_space]", "[state_space]\ncontemporaneous = false", 1)
        text = text.replace(f'name = "{original["experiment"]["name"]}"',
                            f'name = "{name}"', 1)
        expected = copy.deepcopy(original)
        expected["state_space"]["contemporaneous"] = False
        expected["experiment"]["name"] = name
        if tomllib.loads(text) != expected:
            raise ValueError(f"Unexpected configuration difference: {source}")
        validated = load_experiment_config(source, raw_config=expected)
        if validated.contemporaneous or validated.total_epochs != 500:
            raise ValueError(f"Unexpected temporal-only training setup: {source}")
        if validated.device != row["device"]:
            raise ValueError(f"Device mismatch in source manifest: {source}")
        prepared.append((dict(
            index=row["index"], source_run_id=row["source_run_id"],
            source_config=str(source.resolve()), run_name=name,
            device=row["device"], config=str(campaign / "configs" / f"run_{row['index']}.toml"),
            log=str(campaign / "logs" / f"run_{row['index']}.log"),
            config_sha256=hashlib.sha256(text.encode()).hexdigest(),
        ), text))

    print("Validated 36 matched runs: only run name and contemporaneous differ; "
          "free_bits_nats=0, 500 epochs, 18 runs per GPU.", flush=True)
    if not args.launch:
        return
    subprocess.run(["atq"], check=True, capture_output=True, text=True)
    campaign.mkdir(parents=True, exist_ok=False)
    (campaign / "configs").mkdir()
    (campaign / "logs").mkdir()
    snapshot = campaign / "code"
    snapshot.mkdir()
    for name in ("main.py", "requirements.yml"):
        shutil.copy2(ROOT / name, snapshot / name)
    for name in ("data", "models", "losses", "exp", "utils"):
        shutil.copytree(ROOT / name, snapshot / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    provenance = dict(
        source_manifest=str(args.source_manifest.resolve()), python=sys.executable,
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        code_sha256={str(p.relative_to(snapshot)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted(snapshot.rglob("*")) if p.is_file()},
    )
    (campaign / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    shutil.copy2(args.source_manifest, campaign / "source_manifest.tsv")
    for row, text in prepared:
        Path(row["config"]).write_text(text)

    # Persist each accepted job immediately. Never rerun a partially submitted
    # campaign blindly: inspect this manifest and the queue first.
    with (campaign / "at_jobs.tsv").open("x") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*prepared[0][0], "at_job_id"], delimiter="\t")
        writer.writeheader()
        handle.flush()
        for row, _ in prepared:
            command = [sys.executable, "-B", str(snapshot / "main.py"),
                       "--graph", row["config"], "--device", row["device"]]
            job = (f"cd {shlex.quote(str(ROOT))}\n"
                   f"export PYTHONUNBUFFERED=1\n"
                   f"exec {shlex.join(command)} > {shlex.quote(row['log'])} 2>&1\n")
            result = subprocess.run(["at", "now"], input=job, text=True,
                                    capture_output=True, check=True)
            match = re.search(r"\bjob (\d+)\b", result.stdout + result.stderr)
            if match is None:
                raise RuntimeError(f"Cannot identify submitted job: {result.stdout}{result.stderr}")
            writer.writerow(dict(row, at_job_id=match[1]))
            handle.flush()
            print(f"Submitted {row['index']} on {row['device']}: job {match[1]}", flush=True)
    print(f"Manifest: {campaign / 'at_jobs.tsv'}", flush=True)


if __name__ == "__main__":
    main()
