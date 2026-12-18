#!/usr/bin/env python3
"""Launch temporal-only counterparts of an existing KL sweep."""

from __future__ import annotations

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


KL_FIELDS = (
    "z_kl_weight",
    "epsilon_kl_weight",
    "masked_target_z_kl_weight",
)


def temporal_config(source_text: str, source: dict, run_name: str) -> str:
    """Change only the run name and contemporaneous graph setting."""

    original_name = source["experiment"]["name"]
    text = source_text.replace(
        f'name = {json.dumps(original_name)}',
        f'name = {json.dumps(run_name)}',
        1,
    )
    pattern = r"(?m)^contemporaneous\s*=\s*true\s*$"
    if re.search(pattern, text):
        text = re.sub(pattern, "contemporaneous = false", text, count=1)
    elif "contemporaneous" not in source["state_space"]:
        text = text.replace(
            "[state_space]",
            "[state_space]\ncontemporaneous = false",
            1,
        )
    else:
        raise ValueError("Source configuration is already temporal-only")

    expected = copy.deepcopy(source)
    expected["experiment"]["name"] = run_name
    expected["state_space"]["contemporaneous"] = False
    if tomllib.loads(text) != expected:
        raise ValueError(f"Unexpected configuration difference for {run_name}")
    return text


def prepare_runs(source_manifest: Path, campaign: Path) -> list[tuple[dict, str]]:
    with source_manifest.open(encoding="utf-8") as handle:
        source_rows = list(csv.DictReader(handle, delimiter="\t"))
    if len(source_rows) != 30:
        raise ValueError(f"Expected 30 source runs, found {len(source_rows)}")

    prepared = []
    seen = set()
    for source_row in source_rows:
        variant = source_row["variant"]
        source_index = source_row["source_index"]
        identity = (variant, source_index)
        if identity in seen:
            raise ValueError(f"Duplicate source run: {identity}")
        seen.add(identity)

        source_path = Path(source_row["config"])
        source_text = source_path.read_text(encoding="utf-8")
        source = tomllib.loads(source_text)
        if not source["state_space"].get("contemporaneous", True):
            raise ValueError(f"Source is already temporal-only: {source_path}")
        weight = float(source_row["kl_weight"])
        if any(float(source["loss"][field]) != weight for field in KL_FIELDS):
            raise ValueError(f"KL mismatch in {source_path}")

        run_name = source_row["run_name"].replace(
            "new_graph_fb0_", "temporal_only_fb0_", 1
        )
        text = temporal_config(source_text, source, run_name)
        expected = tomllib.loads(text)
        validated = load_experiment_config(source_path, raw_config=expected)
        if (
            validated.contemporaneous
            or validated.total_epochs != 500
            or validated.device != source_row["device"]
            or any(getattr(validated, field) != weight for field in KL_FIELDS)
        ):
            raise ValueError(f"Invalid temporal-only configuration: {run_name}")

        config_path = campaign / "configs" / f"{variant}_run_{source_index}.toml"
        log_path = campaign / "logs" / f"{variant}_run_{source_index}.log"
        prepared.append(
            (
                {
                    "variant": variant,
                    "kl_weight": f"{weight:g}",
                    "source_index": source_index,
                    "source_run_id": source_row["source_run_id"],
                    "source_config": str(source_path.resolve()),
                    "run_name": run_name,
                    "device": source_row["device"],
                    "config": str(config_path),
                    "log": str(log_path),
                    "config_sha256": hashlib.sha256(text.encode()).hexdigest(),
                },
                text,
            )
        )

    variants = {row["variant"] for row, _ in prepared}
    if variants != {"kl005", "kl01"}:
        raise ValueError(f"Unexpected variants: {sorted(variants)}")
    if any(sum(row["variant"] == variant for row, _ in prepared) != 15 for variant in variants):
        raise ValueError("Expected 15 configurations for each KL variant")
    return prepared


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--campaign-dir", type=Path, required=True)
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()

    campaign = args.campaign_dir.resolve()
    if campaign.exists():
        raise FileExistsError(f"Refusing duplicate campaign: {campaign}")
    source_manifest = args.source_manifest.resolve()
    prepared = prepare_runs(source_manifest, campaign)
    print(
        "Validated 30 temporal-only runs: 15 at KL=0.05 and 15 at KL=0.1; "
        "only the run name and contemporaneous setting differ from the graph sweep.",
        flush=True,
    )
    if not args.launch:
        return

    subprocess.run(["atq"], check=True, capture_output=True, text=True)
    campaign.mkdir(parents=True)
    (campaign / "configs").mkdir()
    (campaign / "logs").mkdir()

    source_campaign = source_manifest.parent
    source_code = source_campaign / "code"
    if not source_code.is_dir():
        raise FileNotFoundError(f"Source code snapshot is missing: {source_code}")
    snapshot = campaign / "code"
    shutil.copytree(source_code, snapshot)
    shutil.copy2(source_manifest, campaign / "source_manifest.tsv")
    for row, text in prepared:
        Path(row["config"]).write_text(text, encoding="utf-8")

    provenance = {
        "source_manifest": str(source_manifest),
        "source_code_snapshot": str(source_code.resolve()),
        "python": sys.executable,
        "changed_fields": ["experiment.name", "state_space.contemporaneous"],
        "code_sha256": {
            str(path.relative_to(snapshot)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(snapshot.rglob("*"))
            if path.is_file()
        },
    }
    (campaign / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )

    manifest_path = campaign / "at_jobs.tsv"
    with manifest_path.open("x", encoding="utf-8", newline="") as handle:
        fields = [*prepared[0][0], "at_job_id"]
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        handle.flush()
        for row, _ in prepared:
            command = [
                sys.executable,
                "-B",
                str(snapshot / "main.py"),
                "--graph",
                row["config"],
                "--device",
                row["device"],
            ]
            job = (
                f"cd {shlex.quote(str(ROOT))}\n"
                "export PYTHONUNBUFFERED=1\n"
                f"exec {shlex.join(command)} > {shlex.quote(row['log'])} 2>&1\n"
            )
            result = subprocess.run(
                ["at", "now"],
                input=job,
                text=True,
                capture_output=True,
                check=True,
            )
            match = re.search(r"\bjob (\d+)\b", result.stdout + result.stderr)
            if match is None:
                raise RuntimeError(
                    f"Cannot identify submitted job: {result.stdout}{result.stderr}"
                )
            writer.writerow({**row, "at_job_id": match[1]})
            handle.flush()
            print(
                f"Submitted {row['variant']} source {row['source_index']} "
                f"on {row['device']}: job {match[1]}",
                flush=True,
            )
    print(f"Manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
