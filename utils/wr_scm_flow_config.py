"""TOML configuration loading for WR SCM-flow experiments."""

from __future__ import annotations

import json
import math
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from data.wr_state_space_dataset import load_state_space_defaults
from main import load_graph_config
from utils.training import nonnegative_int, table


@dataclass(frozen=True)
class WRSCMFlowConfig:
    """Flat experiment config loaded from the TOML file."""

    graph_path: Path
    run_name: str
    output_dir: Path
    seed: int
    deterministic: bool

    data_dir: Path
    boundaries_csv: Path
    splits: tuple[str, ...]
    train_split: str
    normalize: bool

    sample_rate_hz: float
    window_seconds: float
    stride_seconds: float
    chunk_length: int
    regular_chunk_stride: int
    transition_chunk_stride: int

    batch_size: int
    num_workers: int
    shuffle_train: bool
    shuffle_eval: bool

    latent_dim: int
    hidden_dim: int
    masked_reconstruction_nodes: tuple[str, ...]
    masked_reconstruction_enabled: bool
    masked_reconstruction_use_observed_target_history: bool
    masked_reconstruction_skip_initial_window: bool
    encoder_num_hidden_layers: int
    encoder_use_node_embedding: bool
    decoder_num_hidden_layers: int
    decoder_use_node_embedding: bool
    affine_scm_flow_min_scale: float
    affine_scm_flow_num_hidden_layers: int
    temporal_prior_num_hidden_layers: int
    temporal_prior_min_logvar: float
    temporal_prior_max_logvar: float
    temporal_prior_initial_logvar: float
    temporal_prior_condition_on_elapsed_time: bool
    scm_condition_on_regime: bool
    scm_regime_embedding_dim: int
    vae_min_logvar: float
    vae_max_logvar: float
    vae_initial_logvar: float
    vae_sample_eval: bool

    objective: str
    reconstruction_weight: float
    masked_reconstruction_weight: float
    masked_first_difference_weight: float
    masked_target_z_kl_weight: float
    z_kl_weight: float
    epsilon_kl_weight: float
    free_bits_nats: float

    curriculum_reconstruction_pretrain_epochs: int
    curriculum_dynamic_prior_warmup_epochs: int
    curriculum_epsilon_kl_warmup_epochs: int
    curriculum_full_vae_epochs: int
    curriculum_masked_target_warmup_epochs: int
    curriculum_masked_target_finetune_epochs: int
    total_epochs: int
    learning_rate: float
    weight_decay: float
    device: str
    grad_clip_norm: float
    log_every: int
    eval_every: int
    save_best: bool
    max_train_batches: int
    max_eval_batches: int

    streaming_evaluation_enabled: bool
    streaming_evaluation_every: int
    streaming_evaluation_num_samples: int
    streaming_evaluation_batch_size: int
    streaming_evaluation_threshold_percentile: float
    streaming_evaluation_interval_levels: tuple[float, ...]
    streaming_evaluation_plot_every: int

    wandb_enabled: bool
    wandb_project: str
    wandb_entity: str
    wandb_mode: str
    wandb_tags: tuple[str, ...]
    wandb_watch_model: bool
    wandb_log_reconstruction_plots: bool
    wandb_reconstruction_plot_every: int
    wandb_reconstruction_plot_max_chunks: int
    wandb_reconstruction_plot_max_windows: int
    wandb_reconstruction_table_max_chunks: int
    wandb_reconstruction_table_max_windows: int
    wandb_reconstruction_plot_channel: str
    wandb_log_latent_plots: bool
    wandb_latent_plot_every: int
    wandb_latent_plot_node: str
    wandb_latent_plot_max_chunks: int
    contemporaneous: bool = True


def save_run_config(
    config: WRSCMFlowConfig, raw_config: dict[str, Any], path: Path
) -> WRSCMFlowConfig:
    """Save scalar/array/table settings as TOML and verify the effective config."""

    lines: list[str] = []

    def write_table(values: dict[str, Any], keys: tuple[str, ...] = ()) -> None:
        if keys:
            lines.append("[" + ".".join(json.dumps(key) for key in keys) + "]")
        for key, value in values.items():
            if not isinstance(value, dict):
                lines.append(
                    f"{json.dumps(key)} = "
                    + json.dumps(value, ensure_ascii=False, allow_nan=False)
                )
        lines.append("")
        for key, value in values.items():
            if isinstance(value, dict):
                write_table(value, (*keys, key))

    write_table(raw_config)
    text = "\n".join(lines)
    assert tomllib.loads(text) == raw_config, "Run TOML changed configuration values"
    path = path.resolve()
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)
    saved = load_experiment_config(path)
    assert saved == replace(config, graph_path=path), "Run TOML differs from effective config"
    return saved


def load_experiment_config(
    path: str | Path,
    raw_config: dict[str, Any] | None = None,
) -> WRSCMFlowConfig:
    """Load the end-to-end training config from one TOML file."""

    graph_path = Path(path)
    if not graph_path.exists():
        raise FileNotFoundError(f"Config does not exist: {graph_path}")
    if raw_config is None:
        with graph_path.open("rb") as handle:
            raw = tomllib.load(handle)
    else:
        raw = raw_config

    experiment = table(raw, "experiment")
    graph = table(raw, "graph")
    data = table(raw, "data")
    loader = table(raw, "dataloader")
    model = table(raw, "model")
    masked_reconstruction = table(model, "masked_reconstruction")
    encoder = table(model, "encoder")
    decoder = table(model, "decoder")
    affine_scm_flow = table(model, "affine_scm_flow")
    temporal_prior = table(model, "temporal_prior")
    regime = table(model, "regime")
    vae = table(model, "vae")
    loss = table(raw, "loss")
    curriculum = table(raw, "curriculum")
    training = table(raw, "training")
    streaming_evaluation = table(raw, "streaming_evaluation")
    if "stride_seconds" in streaming_evaluation:
        raise ValueError(
            "streaming_evaluation.stride_seconds was removed; streaming "
            "evaluation uses state_space.default_stride_seconds"
        )
    wandb_cfg = table(raw, "wandb")
    state_space = load_state_space_defaults(graph_path, raw_config=raw)

    sample_rate_hz = float(state_space["sample_rate_hz"])
    window_seconds = float(state_space["window_seconds"])
    stride_seconds = float(state_space["stride_seconds"])
    if not math.isfinite(sample_rate_hz) or sample_rate_hz <= 0.0:
        raise ValueError("state_space.default_sample_rate_hz must be > 0")
    if not math.isfinite(window_seconds) or window_seconds <= 0.0:
        raise ValueError("state_space.default_context_seconds must be > 0")
    if not math.isfinite(stride_seconds) or stride_seconds <= 0.0:
        raise ValueError("state_space.default_stride_seconds must be > 0")
    window_samples_float = window_seconds * sample_rate_hz
    stride_samples_float = stride_seconds * sample_rate_hz
    window_samples = int(round(window_samples_float))
    stride_samples = int(round(stride_samples_float))
    if not math.isclose(
        window_samples_float,
        window_samples,
        rel_tol=0.0,
        abs_tol=1e-8,
    ):
        raise ValueError(
            "state_space.default_context_seconds must map to a whole sample"
        )
    if not math.isclose(
        stride_samples_float,
        stride_samples,
        rel_tol=0.0,
        abs_tol=1e-8,
    ):
        raise ValueError(
            "state_space.default_stride_seconds must map to a whole sample"
        )
    if stride_samples < 1 or stride_samples > window_samples:
        raise ValueError(
            "state_space.default_stride_seconds must be between one sample "
            "and the context-window duration"
        )

    splits = tuple(data.get("splits", ("train", "val", "test")))
    if not splits:
        raise ValueError("data.splits must contain at least one split")
    if not all(isinstance(split, str) for split in splits):
        raise ValueError("data.splits must be a list of strings")
    train_split = str(data.get("train_split", "train"))
    if train_split not in splits:
        raise ValueError(f"data.train_split={train_split!r} must be in data.splits")

    regular_chunk_stride = state_space["regular_chunk_stride"]
    if regular_chunk_stride is None:
        regular_chunk_stride = state_space["chunk_length"]
    chunk_length = int(state_space["chunk_length"])
    regular_chunk_stride = int(regular_chunk_stride)
    transition_chunk_stride = int(state_space["transition_chunk_stride"])
    if chunk_length < 1:
        raise ValueError("state_space.default_chunk_length must be >= 1")
    if regular_chunk_stride < 1:
        raise ValueError("state_space.default_regular_chunk_stride must be >= 1")
    if transition_chunk_stride < 1:
        raise ValueError("state_space.default_transition_chunk_stride must be >= 1")

    reconstruction_pretrain_epochs = nonnegative_int(
        curriculum,
        "reconstruction_pretrain_epochs",
    )
    dynamic_prior_warmup_epochs = nonnegative_int(
        curriculum,
        "dynamic_prior_warmup_epochs",
    )
    epsilon_kl_warmup_epochs = nonnegative_int(
        curriculum,
        "epsilon_kl_warmup_epochs",
    )
    full_vae_epochs = nonnegative_int(curriculum, "full_vae_epochs")
    masked_target_warmup_epochs = nonnegative_int(
        curriculum,
        "masked_target_warmup_epochs",
    )
    masked_target_finetune_epochs = nonnegative_int(
        curriculum,
        "masked_target_finetune_epochs",
    )
    if masked_target_warmup_epochs > masked_target_finetune_epochs:
        raise ValueError(
            "curriculum.masked_target_warmup_epochs must be <= "
            "curriculum.masked_target_finetune_epochs"
        )
    total_epochs = (
        reconstruction_pretrain_epochs
        + dynamic_prior_warmup_epochs
        + epsilon_kl_warmup_epochs
        + full_vae_epochs
        + masked_target_finetune_epochs
    )
    if total_epochs < 1:
        raise ValueError("At least one curriculum phase must have epochs > 0")

    wandb_tags = tuple(wandb_cfg.get("tags", ()))
    if not all(isinstance(tag, str) for tag in wandb_tags):
        raise ValueError("wandb.tags must be a list of strings")

    reconstruction_plot_max_chunks = int(wandb_cfg.get("reconstruction_plot_max_chunks", 8))
    if reconstruction_plot_max_chunks < 1:
        raise ValueError("wandb.reconstruction_plot_max_chunks must be >= 1")
    reconstruction_plot_max_windows = int(wandb_cfg.get("reconstruction_plot_max_windows", 4))
    if reconstruction_plot_max_windows < 1:
        raise ValueError("wandb.reconstruction_plot_max_windows must be >= 1")
    reconstruction_table_max_chunks = int(
        wandb_cfg.get("reconstruction_table_max_chunks", reconstruction_plot_max_chunks)
    )
    if reconstruction_table_max_chunks < 0:
        raise ValueError("wandb.reconstruction_table_max_chunks must be >= 0")
    reconstruction_table_max_windows = int(
        wandb_cfg.get("reconstruction_table_max_windows", state_space["chunk_length"])
    )
    if reconstruction_table_max_windows < 1:
        raise ValueError("wandb.reconstruction_table_max_windows must be >= 1")

    latent_plot_every = int(
        wandb_cfg.get("latent_plot_every", wandb_cfg.get("reconstruction_plot_every", 1))
    )
    if latent_plot_every < 0:
        raise ValueError("wandb.latent_plot_every must be >= 0")
    latent_plot_max_chunks = int(wandb_cfg.get("latent_plot_max_chunks", 0))
    if latent_plot_max_chunks < 0:
        raise ValueError("wandb.latent_plot_max_chunks must be >= 0")

    objective = str(loss.get("objective", "icm_vae_state_space"))
    if objective != "icm_vae_state_space":
        raise ValueError("loss.objective must be 'icm_vae_state_space'")

    scm_condition_on_regime = bool(regime.get("condition_scm", False))
    scm_regime_embedding_dim = int(regime.get("embedding_dim", 0))
    if scm_regime_embedding_dim < 0:
        raise ValueError("model.regime.embedding_dim must be >= 0")
    if scm_condition_on_regime and scm_regime_embedding_dim < 1:
        raise ValueError(
            "model.regime.embedding_dim must be >= 1 when "
            "model.regime.condition_scm is true"
        )
    if not scm_condition_on_regime:
        scm_regime_embedding_dim = 0

    latent_dim = int(model.get("latent_dim", 0))
    if latent_dim < 1:
        raise ValueError("model.latent_dim must be >= 1")
    hidden_dim = int(model.get("hidden_dim", 0))
    if hidden_dim < 1:
        raise ValueError("model.hidden_dim must be >= 1")
    for component_name, component in (
        ("encoder", encoder),
        ("decoder", decoder),
        ("affine_scm_flow", affine_scm_flow),
        ("temporal_prior", temporal_prior),
    ):
        if "hidden_dim" in component:
            raise ValueError(
                f"model.{component_name}.hidden_dim was removed; "
                "use model.hidden_dim"
            )

    raw_masked_reconstruction_nodes = graph.get("masked_reconstruction_nodes", ())
    if not isinstance(raw_masked_reconstruction_nodes, list | tuple):
        raise ValueError("graph.masked_reconstruction_nodes must be a list of strings")
    masked_reconstruction_nodes = tuple(raw_masked_reconstruction_nodes)
    if not all(isinstance(node, str) for node in masked_reconstruction_nodes):
        raise ValueError("graph.masked_reconstruction_nodes must be a list of strings")

    masked_reconstruction_weight = float(loss.get("masked_reconstruction_weight", 0.0))
    if masked_reconstruction_weight < 0.0:
        raise ValueError("loss.masked_reconstruction_weight must be >= 0")
    masked_first_difference_weight = float(
        loss.get("masked_first_difference_weight", 0.0)
    )
    if masked_first_difference_weight < 0.0:
        raise ValueError("loss.masked_first_difference_weight must be >= 0")
    masked_target_z_kl_weight = float(
        loss.get("masked_target_z_kl_weight", 0.0)
    )
    if not math.isfinite(masked_target_z_kl_weight) or masked_target_z_kl_weight < 0.0:
        raise ValueError("loss.masked_target_z_kl_weight must be >= 0")
    masked_reconstruction_enabled = bool(
        masked_reconstruction.get(
            "enabled",
            masked_reconstruction_weight > 0.0
            or masked_first_difference_weight > 0.0,
        )
    )
    masked_use_observed_history = bool(
        masked_reconstruction.get("use_observed_target_history", True)
    )
    if masked_reconstruction_weight > 0.0 and not masked_reconstruction_enabled:
        raise ValueError(
            "loss.masked_reconstruction_weight is > 0, but "
            "model.masked_reconstruction.enabled is false"
        )
    if masked_first_difference_weight > 0.0 and not masked_reconstruction_enabled:
        raise ValueError(
            "loss.masked_first_difference_weight is > 0, but "
            "model.masked_reconstruction.enabled is false"
        )
    if masked_target_z_kl_weight > 0.0 and not masked_reconstruction_enabled:
        raise ValueError(
            "loss.masked_target_z_kl_weight is > 0, but "
            "model.masked_reconstruction.enabled is false"
        )
    if masked_reconstruction_enabled and not masked_use_observed_history:
        raise ValueError(
            "masked reconstruction requires fully teacher-forced observed history"
        )

    encoder_num_hidden_layers = int(encoder.get("num_hidden_layers", 2))
    if encoder_num_hidden_layers < 1:
        raise ValueError("model.encoder.num_hidden_layers must be >= 1")
    decoder_num_hidden_layers = int(decoder.get("num_hidden_layers", 2))
    if decoder_num_hidden_layers < 1:
        raise ValueError("model.decoder.num_hidden_layers must be >= 1")
    affine_scm_flow_num_hidden_layers = int(
        affine_scm_flow.get("num_hidden_layers", 2)
    )
    if affine_scm_flow_num_hidden_layers < 1:
        raise ValueError("model.affine_scm_flow.num_hidden_layers must be >= 1")
    temporal_prior_num_hidden_layers = int(
        temporal_prior.get("num_hidden_layers", 2)
    )
    if temporal_prior_num_hidden_layers < 1:
        raise ValueError("model.temporal_prior.num_hidden_layers must be >= 1")
    temporal_prior_min_logvar = float(temporal_prior.get("min_logvar", -6.0))
    temporal_prior_max_logvar = float(temporal_prior.get("max_logvar", 1.0))
    temporal_prior_initial_logvar = float(
        temporal_prior.get("initial_logvar", -3.5)
    )
    temporal_prior_condition_on_elapsed_time = bool(
        temporal_prior.get("condition_on_elapsed_time", False)
    )
    if temporal_prior_min_logvar > temporal_prior_max_logvar:
        raise ValueError(
            "model.temporal_prior.min_logvar must be <= "
            "model.temporal_prior.max_logvar"
        )
    if not (
        temporal_prior_min_logvar
        <= temporal_prior_initial_logvar
        <= temporal_prior_max_logvar
    ):
        raise ValueError(
            "model.temporal_prior.initial_logvar must be between min_logvar "
            "and max_logvar"
        )

    z_kl_weight = float(loss.get("z_kl_weight", 0.0))
    epsilon_kl_weight = float(loss.get("epsilon_kl_weight", 0.0))
    free_bits_nats = float(loss.get("free_bits_nats", 0.0))
    if (
        not math.isfinite(z_kl_weight)
        or not math.isfinite(epsilon_kl_weight)
        or z_kl_weight < 0.0
        or epsilon_kl_weight < 0.0
    ):
        raise ValueError("loss KL weights must be >= 0")
    if not math.isfinite(free_bits_nats) or free_bits_nats < 0.0:
        raise ValueError("loss.free_bits_nats must be >= 0")

    streaming_evaluation_every = int(streaming_evaluation.get("every", 1))
    if streaming_evaluation_every < 0:
        raise ValueError("streaming_evaluation.every must be >= 0")
    streaming_evaluation_num_samples = int(
        streaming_evaluation.get("num_samples", 100)
    )
    if streaming_evaluation_num_samples < 2:
        raise ValueError("streaming_evaluation.num_samples must be >= 2")
    streaming_evaluation_batch_size = int(
        streaming_evaluation.get("batch_size", 64)
    )
    if streaming_evaluation_batch_size < 1:
        raise ValueError("streaming_evaluation.batch_size must be >= 1")
    streaming_evaluation_threshold_percentile = float(
        streaming_evaluation.get("threshold_percentile", 95.0)
    )
    if not 0.0 <= streaming_evaluation_threshold_percentile <= 100.0:
        raise ValueError(
            "streaming_evaluation.threshold_percentile must be between 0 and 100"
        )
    raw_interval_levels = streaming_evaluation.get("interval_levels", (0.5, 0.9))
    if not isinstance(raw_interval_levels, list | tuple):
        raise ValueError("streaming_evaluation.interval_levels must be a list")
    streaming_evaluation_interval_levels = tuple(
        sorted(float(level) for level in raw_interval_levels)
    )
    if any(
        level <= 0.0 or level >= 1.0
        for level in streaming_evaluation_interval_levels
    ):
        raise ValueError(
            "streaming_evaluation.interval_levels values must be between 0 and 1"
        )
    if len(set(streaming_evaluation_interval_levels)) != len(
        streaming_evaluation_interval_levels
    ):
        raise ValueError("streaming_evaluation.interval_levels must be unique")
    if not {0.5, 0.9}.issubset(set(streaming_evaluation_interval_levels)):
        raise ValueError(
            "streaming_evaluation.interval_levels must include 0.5 and 0.9"
        )
    streaming_evaluation_plot_every = int(
        streaming_evaluation.get("plot_every", 10)
    )
    if streaming_evaluation_plot_every < 0:
        raise ValueError("streaming_evaluation.plot_every must be >= 0")
    streaming_evaluation_enabled = bool(
        streaming_evaluation.get("enabled", False)
    )
    if streaming_evaluation_enabled and not masked_reconstruction_enabled:
        raise ValueError(
            "streaming_evaluation.enabled requires "
            "model.masked_reconstruction.enabled=true"
        )

    return WRSCMFlowConfig(
        contemporaneous=load_graph_config(
            graph_path, raw_config=raw
        ).state_space.contemporaneous,
        graph_path=graph_path,
        run_name=str(experiment.get("name", "wr_affine_scm_flow_ae")),
        output_dir=Path(experiment.get("output_dir", "outputs/experiments")),
        seed=int(experiment.get("seed", 7)),
        deterministic=bool(experiment.get("deterministic", True)),
        data_dir=Path(data.get("data_dir", "datasets/wr_data")),
        boundaries_csv=Path(
            data.get("boundaries_csv", "outputs/manual_regimes/manual_regime_boundaries.csv")
        ),
        splits=splits,
        train_split=train_split,
        normalize=bool(data.get("normalize", True)),
        sample_rate_hz=sample_rate_hz,
        window_seconds=window_seconds,
        stride_seconds=stride_seconds,
        chunk_length=chunk_length,
        regular_chunk_stride=regular_chunk_stride,
        transition_chunk_stride=transition_chunk_stride,
        batch_size=int(loader.get("batch_size", 8)),
        num_workers=int(loader.get("num_workers", 0)),
        shuffle_train=bool(loader.get("shuffle_train", True)),
        shuffle_eval=bool(loader.get("shuffle_eval", False)),
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        masked_reconstruction_nodes=masked_reconstruction_nodes,
        masked_reconstruction_enabled=masked_reconstruction_enabled,
        masked_reconstruction_use_observed_target_history=masked_use_observed_history,
        masked_reconstruction_skip_initial_window=bool(
            masked_reconstruction.get("skip_initial_window", True)
        ),
        encoder_num_hidden_layers=encoder_num_hidden_layers,
        encoder_use_node_embedding=bool(encoder.get("use_node_embedding", True)),
        decoder_num_hidden_layers=decoder_num_hidden_layers,
        decoder_use_node_embedding=bool(decoder.get("use_node_embedding", True)),
        affine_scm_flow_min_scale=float(affine_scm_flow.get("min_scale", 1e-4)),
        affine_scm_flow_num_hidden_layers=affine_scm_flow_num_hidden_layers,
        temporal_prior_num_hidden_layers=temporal_prior_num_hidden_layers,
        temporal_prior_min_logvar=temporal_prior_min_logvar,
        temporal_prior_max_logvar=temporal_prior_max_logvar,
        temporal_prior_initial_logvar=temporal_prior_initial_logvar,
        temporal_prior_condition_on_elapsed_time=(
            temporal_prior_condition_on_elapsed_time
        ),
        scm_condition_on_regime=scm_condition_on_regime,
        scm_regime_embedding_dim=scm_regime_embedding_dim,
        vae_min_logvar=float(vae.get("min_logvar", -8.0)),
        vae_max_logvar=float(vae.get("max_logvar", 4.0)),
        vae_initial_logvar=float(vae.get("initial_logvar", -6.0)),
        vae_sample_eval=bool(vae.get("sample_eval", False)),
        objective=objective,
        reconstruction_weight=float(loss.get("reconstruction_weight", 1.0)),
        masked_reconstruction_weight=masked_reconstruction_weight,
        masked_first_difference_weight=masked_first_difference_weight,
        masked_target_z_kl_weight=masked_target_z_kl_weight,
        z_kl_weight=z_kl_weight,
        epsilon_kl_weight=epsilon_kl_weight,
        free_bits_nats=free_bits_nats,
        curriculum_reconstruction_pretrain_epochs=reconstruction_pretrain_epochs,
        curriculum_dynamic_prior_warmup_epochs=dynamic_prior_warmup_epochs,
        curriculum_epsilon_kl_warmup_epochs=epsilon_kl_warmup_epochs,
        curriculum_full_vae_epochs=full_vae_epochs,
        curriculum_masked_target_warmup_epochs=(
            masked_target_warmup_epochs
        ),
        curriculum_masked_target_finetune_epochs=masked_target_finetune_epochs,
        total_epochs=total_epochs,
        learning_rate=float(training.get("learning_rate", 1e-3)),
        weight_decay=float(training.get("weight_decay", 0.0)),
        device=str(training.get("device", "auto")),
        grad_clip_norm=float(training.get("grad_clip_norm", 1.0)),
        log_every=int(training.get("log_every", 20)),
        eval_every=int(training.get("eval_every", 1)),
        save_best=bool(training.get("save_best", True)),
        max_train_batches=int(training.get("max_train_batches", 0)),
        max_eval_batches=int(training.get("max_eval_batches", 0)),
        streaming_evaluation_enabled=streaming_evaluation_enabled,
        streaming_evaluation_every=streaming_evaluation_every,
        streaming_evaluation_num_samples=streaming_evaluation_num_samples,
        streaming_evaluation_batch_size=streaming_evaluation_batch_size,
        streaming_evaluation_threshold_percentile=(
            streaming_evaluation_threshold_percentile
        ),
        streaming_evaluation_interval_levels=(
            streaming_evaluation_interval_levels
        ),
        streaming_evaluation_plot_every=streaming_evaluation_plot_every,
        wandb_enabled=bool(wandb_cfg.get("enabled", False)),
        wandb_project=str(wandb_cfg.get("project", "vae_scm_wr")),
        wandb_entity=str(wandb_cfg.get("entity", "")),
        wandb_mode=str(wandb_cfg.get("mode", "online")),
        wandb_tags=wandb_tags,
        wandb_watch_model=bool(wandb_cfg.get("watch_model", False)),
        wandb_log_reconstruction_plots=bool(
            wandb_cfg.get("log_reconstruction_plots", True)
        ),
        wandb_reconstruction_plot_every=int(
            wandb_cfg.get("reconstruction_plot_every", 1)
        ),
        wandb_reconstruction_plot_max_chunks=reconstruction_plot_max_chunks,
        wandb_reconstruction_plot_max_windows=reconstruction_plot_max_windows,
        wandb_reconstruction_table_max_chunks=reconstruction_table_max_chunks,
        wandb_reconstruction_table_max_windows=reconstruction_table_max_windows,
        wandb_reconstruction_plot_channel=str(
            wandb_cfg.get("reconstruction_plot_channel", "EGTp")
        ),
        wandb_log_latent_plots=bool(wandb_cfg.get("log_latent_plots", True)),
        wandb_latent_plot_every=latent_plot_every,
        wandb_latent_plot_node=str(wandb_cfg.get("latent_plot_node", "Y")),
        wandb_latent_plot_max_chunks=latent_plot_max_chunks,
    )
