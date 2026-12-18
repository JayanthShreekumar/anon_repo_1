#!/usr/bin/env python3
"""Run the 15 unique KL=0.001 configurations at two new KL weights."""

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
VARIANTS = (("kl005", 0.05), ("kl01", 0.1))


def configuration_key(config: dict) -> str:
    """Return a key that ignores only the old run name."""

    comparable = copy.deepcopy(config)
    comparable["experiment"]["name"] = "<run-name>"
    return json.dumps(comparable, sort_keys=True)


def replace_setting(text: str, setting: str, value: str) -> str:
    pattern = rf"(?m)^({re.escape(setting)}\s*=\s*)[^\n#]+"
    updated, count = re.subn(pattern, rf"\g<1>{value}", text)
    if count != 1:
        raise ValueError(f"Expected one {setting!r} setting, found {count}")
    return updated


def unique_sources(manifest: Path) -> list[tuple[dict, dict, str]]:
    with manifest.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))

    selected = []
    seen = set()
    raw_matches = 0
    for row in rows:
        source = Path(row["config"])
        text = source.read_text(encoding="utf-8")
        config = tomllib.loads(text)
        if any(float(config["loss"][field]) != 0.001 for field in KL_FIELDS):
            continue
        raw_matches += 1
        key = configuration_key(config)
        if key in seen:
            continue
        seen.add(key)
        selected.append((row, config, text))

    if raw_matches != 18 or len(selected) != 15:
        raise ValueError(
            f"Expected 18 matching runs and 15 unique configurations; "
            f"found {raw_matches} and {len(selected)}"
        )
    return selected


def prepare_runs(source_manifest: Path, campaign: Path) -> list[tuple[dict, str]]:
    prepared = []
    for variant, weight in VARIANTS:
        for source_row, original, source_text in unique_sources(source_manifest):
            source_index = source_row["index"]
            name = (
                f"new_graph_fb0_{variant}_r{source_index}_"
                f"src{source_row['source_run_id']}"
            )
            text = source_text
            old_name = f'name = {json.dumps(original["experiment"]["name"])}'
            if text.count(old_name) != 1:
                raise ValueError(f"Cannot uniquely replace the run name in {source_index}")
            text = text.replace(old_name, f'name = {json.dumps(name)}', 1)
            for field in KL_FIELDS:
                text = replace_setting(text, field, f"{weight:g}")

            expected = copy.deepcopy(original)
            expected["experiment"]["name"] = name
            for field in KL_FIELDS:
                expected["loss"][field] = weight
            if tomllib.loads(text) != expected:
                raise ValueError(
                    f"Unexpected configuration difference for {name}"
                )

            validated = load_experiment_config(
                Path(source_row["config"]), raw_config=expected
            )
            if (
                validated.total_epochs != 500
                or validated.device != source_row["device"]
                or any(getattr(validated, field) != weight for field in KL_FIELDS)
            ):
                raise ValueError(f"Invalid resolved configuration for {name}")

            config_path = campaign / "configs" / f"{variant}_run_{source_index}.toml"
            log_path = campaign / "logs" / f"{variant}_run_{source_index}.log"
            prepared.append(
                (
                    {
                        "variant": variant,
                        "kl_weight": f"{weight:g}",
                        "source_index": source_index,
                        "source_run_id": source_row["source_run_id"],
                        "source_config": str(Path(source_row["config"]).resolve()),
                        "run_name": name,
                        "device": source_row["device"],
                        "config": str(config_path),
                        "log": str(log_path),
                        "config_sha256": hashlib.sha256(text.encode()).hexdigest(),
                    },
                    text,
                )
            )
    if len(prepared) != 30:
        raise RuntimeError(f"Expected 30 prepared runs, found {len(prepared)}")
    return prepared


def snapshot_code(destination: Path) -> dict[str, str]:
    destination.mkdir()
    for name in ("main.py", "requirements.yml"):
        shutil.copy2(ROOT / name, destination / name)
    for name in ("data", "models", "losses", "exp", "utils"):
        shutil.copytree(
            ROOT / name,
            destination / name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    return {
        str(path.relative_to(destination)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(destination.rglob("*"))
        if path.is_file()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--campaign-dir", type=Path, required=True)
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()

    campaign = args.campaign_dir.resolve()
    if campaign.exists():
        raise FileExistsError(f"Refusing duplicate campaign: {campaign}")
    prepared = prepare_runs(args.source_manifest.resolve(), campaign)
    print(
        "Validated 15 unique source configurations at each of KL=0.05 and "
        "KL=0.1; only the run name and three KL weights differ.",
        flush=True,
    )
    if not args.launch:
        return

    subprocess.run(["atq"], check=True, capture_output=True, text=True)
    campaign.mkdir(parents=True)
    (campaign / "configs").mkdir()
    (campaign / "logs").mkdir()
    snapshot = campaign / "code"
    provenance = {
        "source_manifest": str(args.source_manifest.resolve()),
        "python": sys.executable,
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "changed_fields": [f"loss.{field}" for field in KL_FIELDS],
        "kl_weights": [weight for _, weight in VARIANTS],
        "code_sha256": snapshot_code(snapshot),
    }
    (campaign / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    shutil.copy2(args.source_manifest, campaign / "source_manifest.tsv")
    for row, text in prepared:
        Path(row["config"]).write_text(text, encoding="utf-8")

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
