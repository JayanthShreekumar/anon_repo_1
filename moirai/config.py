"""Resolved baseline settings and self-contained checkpoint metadata."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from main import load_graph_config, load_toml_config
from moirai import REPO_ROOT, ROOT, UNI2TS_REVISION


@dataclass(frozen=True)
class Config:
    """Record the complete Moirai TOML snapshot and resolved CLI overrides."""

    graph_source: str
    graph_config: dict
    data_dir: str
    boundaries_csv: str
    pretrained: str
    sample_rate_hz: float
    window_seconds: float
    stride_seconds: float
    patch_size: int | None = None
    batch_size: int = 8
    epochs: int = 20
    learning_rate: float = 5e-7
    weight_decay: float = 0.1
    grad_clip_norm: float = 1.0
    num_samples: int = 100
    threshold_percentile: float = 99.0
    seed: int = 7
    device: str = "cpu"
    wandb_enabled: bool = False
    wandb_project: str = "moirai_rq1"
    wandb_entity: str = ""
    wandb_tags: list[str] = field(default_factory=list)

    def __post_init__(self):
        # One previous window is the supported history interval. Keep train and
        # evaluation strides equal to the window, with no gaps or overlap.
        for value in (self.sample_rate_hz, self.window_seconds, self.stride_seconds):
            assert math.isfinite(value) and value > 0, "Time settings must be finite and positive"
        assert self.stride_seconds == self.window_seconds, "This baseline uses non-overlapping train/evaluation windows"
        samples = self.window_seconds * self.sample_rate_hz
        assert math.isclose(samples, round(samples), abs_tol=1e-8), "Window length must map to whole samples"
        assert self.window_samples >= 1
        # Resolve the default once so checkpoints save the concrete patch size.
        if self.patch_size is None:
            object.__setattr__(self, "patch_size", self.window_samples)
        assert self.patch_size >= 1 and self.batch_size >= 1 and self.epochs >= 1
        assert self.num_samples >= 2
        assert 0 <= self.threshold_percentile <= 100
        for value in (self.learning_rate, self.grad_clip_norm):
            assert math.isfinite(value) and value > 0
        assert math.isfinite(self.weight_decay) and self.weight_decay >= 0
        assert isinstance(self.wandb_enabled, bool)
        assert isinstance(self.wandb_project, str) and self.wandb_project.strip()
        assert isinstance(self.wandb_entity, str)
        assert isinstance(self.wandb_tags, list)
        assert all(isinstance(tag, str) and tag.strip() for tag in self.wandb_tags)
        # Each chunk needs a history/current pair. Refuse source configurations
        # whose extra conditioning inputs this baseline does not provide.
        assert self.graph.state_space.contemporaneous, "This baseline uses current parent measurements"
        assert self.graph.state_space.temporal_self_edges, "Previous-window history requires temporal self edges"
        assert self.graph.state_space.default_chunk_length >= 2
        # Earlier checkpoints contain a PIC-VAE TOML. Preserve their input
        # checks when restoring them; new Moirai TOMLs omit these model settings.
        if "model" in self.graph_config:
            assert self.graph_config["model"]["masked_reconstruction"]["use_observed_target_history"], "This comparison requires target history"
            assert not self.graph_config["model"]["regime"]["condition_scm"], "Regime-conditioned PIC-VAE needs additional baseline context"
            assert not self.graph_config["model"]["temporal_prior"]["condition_on_elapsed_time"], "Elapsed-time-conditioned PIC-VAE needs additional baseline context"
        state = self.graph.state_space
        assert state.default_regular_chunk_stride >= 1 and state.default_transition_chunk_stride >= 1, "Chunk strides must be positive"
        assert (state.default_sample_rate_hz, state.default_context_seconds, state.default_stride_seconds) == (
            self.sample_rate_hz, self.window_seconds, self.stride_seconds,
        ), "Saved graph and resolved time settings differ"

    @property
    def window_samples(self):
        return round(self.window_seconds * self.sample_rate_hz)

    @property
    def graph(self):
        # Saved graph contents are authoritative; the original file need not exist.
        # The shared PIC-VAE graph parser requires latent_dim as graph metadata.
        # Moirai never uses it: supply a parser-only constant without adding a
        # misleading PIC-VAE architecture setting to the Moirai TOML.
        raw = {**self.graph_config, "model": {"latent_dim": 1}}
        return load_graph_config(Path(self.graph_source), raw_config=raw)

    @property
    def normalize(self):
        return bool(self.graph_config["data"]["normalize"])


def repo_path(path: str | Path) -> Path:
    return (REPO_ROOT / path).resolve()


def output_path(path: str | Path) -> Path:
    """Confine experiment writes to outputs/, including after resolving symlinks."""

    resolved = repo_path(path)
    assert resolved.is_relative_to(REPO_ROOT / "outputs"), "Run artifacts must be inside outputs/"
    return resolved


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def check_checkout() -> None:
    """Verify the bundled source without distributing private Git history."""

    manifest = json.loads((ROOT / "uni2ts/source_manifest.json").read_text())
    assert manifest["revision"] == UNI2TS_REVISION, "Uni2TS source revision differs"
    for name, expected in manifest["files"].items():
        actual = hashlib.sha256((ROOT / "uni2ts" / name).read_bytes()).hexdigest()
        assert actual == expected, f"Uni2TS source changed: {name}"


def config_from_args(args) -> Config:
    source = repo_path(args.config)
    raw = load_toml_config(source)
    assert set(raw) == {"graph", "state_space", "data", "nodes", "moirai", "wandb"}, "Use the dedicated moirai.toml configuration"
    settings = raw["moirai"]
    for name in (
        "pretrained", "patch_size", "batch_size", "epochs", "learning_rate", "weight_decay",
        "grad_clip_norm", "num_samples", "threshold_percentile", "seed", "device",
    ):
        value = getattr(args, name)
        if value is not None:
            settings[name] = value
    for name in ("data_dir", "boundaries_csv"):
        value = getattr(args, name)
        raw["data"][name] = str(repo_path(raw["data"][name] if value is None else value))
    wandb = raw["wandb"]
    assert set(wandb) == {"enabled", "project", "entity", "tags"}, "Unknown or missing W&B settings"
    for name in ("enabled", "project", "entity"):
        value = getattr(args, f"wandb_{name}")
        if value is not None:
            wandb[name] = value
    state = raw["state_space"]
    # Apply sampling overrides to the saved snapshot; resolve time fields below.
    # The source TOML is never edited; evaluators later use this saved snapshot.
    for argument, key in (
        (args.sample_rate_hz, "default_sample_rate_hz"),
        (args.window_seconds, "default_context_seconds"),
        (args.stride_seconds, "default_stride_seconds"),
        (args.chunk_length, "default_chunk_length"),
        (args.regular_chunk_stride, "default_regular_chunk_stride"),
        (args.transition_chunk_stride, "default_transition_chunk_stride"),
    ):
        if argument is not None:
            state[key] = argument
    return Config(
        graph_source=str(source), graph_config=raw,
        data_dir=raw["data"]["data_dir"], boundaries_csv=raw["data"]["boundaries_csv"],
        sample_rate_hz=state["default_sample_rate_hz"],
        window_seconds=state["default_context_seconds"],
        stride_seconds=state["default_stride_seconds"],
        wandb_enabled=wandb["enabled"], wandb_project=wandb["project"],
        wandb_entity=wandb["entity"], wandb_tags=wandb["tags"], **settings,
    )


def save_checkpoint(model, path: Path, config: Config, epoch: int, validation_standardized_crps: float, wandb_identity=None) -> None:
    """Save the shared native module and all adapter settings needed to evaluate it."""

    # Native config.json describes Moirai's architecture; run.json supplies the
    # graph restriction, target/channel order, and train-only normalization.
    model.module.save_pretrained(path)
    write_json(path / "run.json", {
        "format_version": 1, "uni2ts_revision": UNI2TS_REVISION,
        "config": asdict(config), "epoch": epoch,
        "selection_metric": "equal_channel_train_standardized_crps",
        "validation_standardized_crps": validation_standardized_crps,
        "channels": model.channels, "targets": model.targets,
        "contexts": model.context_nodes,
        "mean": model.channel_mean.cpu().tolist(), "std": model.channel_std.cpu().tolist(),
        "wandb": wandb_identity,
    })


def checkpoint_digest(path: Path) -> str:
    """Bind calibration to weights, native architecture, and adapter metadata."""

    digest = hashlib.sha256()
    for filename in ("config.json", "model.safetensors", "run.json"):
        digest.update(filename.encode())
        with (path / filename).open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()
