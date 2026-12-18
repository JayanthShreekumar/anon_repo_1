"""Setup helpers for WR SCM-flow experiments."""

from __future__ import annotations

import torch

from data.wr_state_space_dataset import make_wr_dataloaders
from utils.wandb_logger import init_wandb, log_wandb_parameter_counts
from utils.wr_scm_flow_config import save_run_config
from models import (
    AffineSCMFlow,
    GraphTemporalPrior,
    NodeSpec,
    NodeWindowDecoder,
    NodeWindowEncoder,
    load_node_specs,
)
from utils.training import (
    config_to_jsonable,
    parameter_count_metrics,
    seed_worker,
    set_seed,
    write_json,
)


def setup_experiment(experiment) -> None:
    """Build dataloaders, models, optimizer, run metadata, and logging."""

    config = experiment.config
    set_seed(config.seed, deterministic=config.deterministic)
    experiment.loader_generator.manual_seed(config.seed)
    experiment.run_dir.mkdir(parents=True, exist_ok=False)
    config = save_run_config(config, experiment.raw_config, experiment.run_dir / "graph.toml")
    experiment.config = config
    write_json(experiment.run_dir / "config.json", config_to_jsonable(config))

    # The dataloader constructs train first, computes train-only normalization
    # statistics, then reuses those mean/std values for val and test.
    experiment.loaders = make_wr_dataloaders(
        data_dir=config.data_dir,
        boundaries_csv=config.boundaries_csv,
        splits=config.splits,
        train_split=config.train_split,
        batch_size=config.batch_size,
        shuffle_train=config.shuffle_train,
        shuffle_eval=config.shuffle_eval,
        num_workers=config.num_workers,
        generator=experiment.loader_generator,
        worker_init_fn=seed_worker,
        graph_config=config.graph_path,
        sample_rate_hz=config.sample_rate_hz,
        window_seconds=config.window_seconds,
        stride_seconds=config.stride_seconds,
        chunk_length=config.chunk_length,
        regular_chunk_stride=config.regular_chunk_stride,
        transition_chunk_stride=config.transition_chunk_stride,
        normalize=config.normalize,
    )

    train_dataset = experiment.loaders[config.train_split].dataset
    node_specs = load_node_specs(config.graph_path, train_dataset.channels)
    experiment.node_specs = node_specs

    if config.masked_reconstruction_enabled:
        (
            experiment.masked_reconstruction_node_names,
            experiment.masked_reconstruction_channel_indices,
        ) = resolve_masked_reconstruction_targets(config, node_specs)

    configure_plot_indices(experiment, train_dataset, node_specs)
    build_models_and_optimizer(experiment, train_dataset, node_specs)

    experiment.wandb_run = init_wandb(experiment)
    log_wandb_parameter_counts(experiment)
    print_setup_summary(experiment, train_dataset)


def resolve_masked_reconstruction_targets(
    config,
    node_specs: list[NodeSpec],
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Map masked graph node names to raw dataloader channel indices."""

    if not config.masked_reconstruction_nodes:
        raise ValueError(
            "model.masked_reconstruction.enabled is true, but "
            "graph.masked_reconstruction_nodes is empty"
        )

    spec_by_name = {spec.name: spec for spec in node_specs}
    missing = [
        node_name
        for node_name in config.masked_reconstruction_nodes
        if node_name not in spec_by_name
    ]
    if missing:
        raise ValueError(
            "graph.masked_reconstruction_nodes contains unknown graph nodes "
            f"{missing}; available nodes are {list(spec_by_name)}"
        )

    channel_indices: list[int] = []
    for node_name in config.masked_reconstruction_nodes:
        spec = spec_by_name[node_name]
        if not spec.is_observed:
            raise ValueError(
                f"Masked reconstruction node {node_name!r} must be observed"
            )
        channel_indices.extend(spec.channel_indices)

    return config.masked_reconstruction_nodes, tuple(channel_indices)


def configure_plot_indices(experiment, train_dataset, node_specs: list[NodeSpec]) -> None:
    """Resolve W&B plot channel/node names once during setup."""

    config = experiment.config
    if config.wandb_log_reconstruction_plots:
        if config.wandb_reconstruction_plot_channel not in train_dataset.channels:
            raise ValueError(
                "wandb.reconstruction_plot_channel must be one of the dataloader "
                f"channels. Got {config.wandb_reconstruction_plot_channel!r}; "
                f"available channels are {train_dataset.channels}."
            )
        experiment.reconstruction_plot_channel_index = train_dataset.channels.index(
            config.wandb_reconstruction_plot_channel
        )

    if config.wandb_log_latent_plots:
        observed_specs = [spec for spec in node_specs if spec.is_observed]
        latent_node_names = [spec.name for spec in observed_specs]
        if config.wandb_latent_plot_node not in latent_node_names:
            raise ValueError(
                "wandb.latent_plot_node must be an observed graph node. "
                f"Got {config.wandb_latent_plot_node!r}; "
                f"available nodes are {latent_node_names}."
            )
        latent_node = next(
            spec
            for spec in observed_specs
            if spec.name == config.wandb_latent_plot_node
        )
        if latent_node.observed_index is None:
            raise RuntimeError("Observed node is missing its observed index")
        experiment.latent_plot_node_index = latent_node.observed_index
        experiment.latent_plot_channel_index = latent_node.channel_indices[0]
        experiment.latent_plot_channel_name = train_dataset.channels[
            experiment.latent_plot_channel_index
        ]


def build_models_and_optimizer(experiment, train_dataset, node_specs: list[NodeSpec]) -> None:
    """Instantiate encoder, affine SCM-flow, decoder, and optimizer."""

    config = experiment.config
    (
        experiment.encoder,
        experiment.affine_scm_flow,
        experiment.temporal_prior,
        experiment.decoder,
    ) = create_model_modules(
        config=config,
        node_specs=node_specs,
        n_channels=len(train_dataset.channels),
        window_samples=train_dataset.window_samples,
        num_regimes=len(train_dataset.regime_to_id),
        device=experiment.device,
    )

    parameters = list(experiment.encoder.parameters())
    parameters += list(experiment.affine_scm_flow.parameters())
    parameters += list(experiment.temporal_prior.parameters())
    parameters += list(experiment.decoder.parameters())
    experiment.model_parameters = parameters
    experiment.parameter_counts = parameter_count_metrics(
        encoder=experiment.encoder,
        affine_scm_flow=experiment.affine_scm_flow,
        temporal_prior=experiment.temporal_prior,
        decoder=experiment.decoder,
    )
    write_json(experiment.run_dir / "parameter_counts.json", experiment.parameter_counts)
    experiment.optimizer = torch.optim.AdamW(
        parameters,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )


def create_model_modules(
    config,
    node_specs: list[NodeSpec],
    n_channels: int,
    window_samples: int,
    num_regimes: int,
    device: torch.device,
) -> tuple[NodeWindowEncoder, AffineSCMFlow, GraphTemporalPrior, NodeWindowDecoder]:
    """Construct the four model modules from one validated experiment config.

    Training and standalone anomaly evaluation both call this factory. Keeping
    model construction in one place prevents inference from silently using a
    different hidden depth, latent size, node order, or regime configuration
    than the checkpoint was trained with.
    """

    shared_hidden_dim = getattr(config, "hidden_dim", None)
    if shared_hidden_dim is None:
        # Read-only compatibility for artifacts saved before model.hidden_dim
        # became shared. New TOML configs cannot set these legacy fields.
        encoder_hidden_dim = config.encoder_hidden_dim
        affine_scm_flow_hidden_dim = config.affine_scm_flow_hidden_dim
        temporal_prior_hidden_dim = config.temporal_prior_hidden_dim
        decoder_hidden_dim = config.decoder_hidden_dim
    else:
        encoder_hidden_dim = shared_hidden_dim
        affine_scm_flow_hidden_dim = shared_hidden_dim
        temporal_prior_hidden_dim = shared_hidden_dim
        decoder_hidden_dim = shared_hidden_dim

    encoder = NodeWindowEncoder(
        node_specs=node_specs,
        window_samples=window_samples,
        latent_dim=config.latent_dim,
        hidden_dim=encoder_hidden_dim,
        num_hidden_layers=config.encoder_num_hidden_layers,
        use_node_embedding=config.encoder_use_node_embedding,
        min_logvar=config.vae_min_logvar,
        max_logvar=config.vae_max_logvar,
        initial_logvar=config.vae_initial_logvar,
    ).to(device)
    affine_scm_flow = AffineSCMFlow(
        graph_path=config.graph_path,
        node_specs=node_specs,
        latent_dim=config.latent_dim,
        hidden_dim=affine_scm_flow_hidden_dim,
        min_scale=config.affine_scm_flow_min_scale,
        num_hidden_layers=config.affine_scm_flow_num_hidden_layers,
        num_regimes=(
            num_regimes if config.scm_condition_on_regime else 0
        ),
        regime_embedding_dim=config.scm_regime_embedding_dim,
    ).to(device)
    temporal_prior = GraphTemporalPrior(
        graph_path=config.graph_path,
        node_specs=node_specs,
        latent_dim=config.latent_dim,
        hidden_dim=temporal_prior_hidden_dim,
        num_hidden_layers=config.temporal_prior_num_hidden_layers,
        min_logvar=config.temporal_prior_min_logvar,
        max_logvar=config.temporal_prior_max_logvar,
        initial_logvar=config.temporal_prior_initial_logvar,
        num_regimes=(num_regimes if config.scm_condition_on_regime else 0),
        regime_embedding_dim=config.scm_regime_embedding_dim,
        condition_on_elapsed_time=getattr(
            config,
            "temporal_prior_condition_on_elapsed_time",
            False,
        ),
    ).to(device)
    decoder = NodeWindowDecoder(
        node_specs=node_specs,
        n_channels=n_channels,
        window_samples=window_samples,
        latent_dim=config.latent_dim,
        hidden_dim=decoder_hidden_dim,
        use_node_embedding=config.decoder_use_node_embedding,
        num_hidden_layers=config.decoder_num_hidden_layers,
    ).to(device)
    expected_contemporaneous = getattr(config, "contemporaneous", True)
    if any(
        module.contemporaneous != expected_contemporaneous
        for module in (affine_scm_flow, temporal_prior)
    ):
        raise ValueError(
            "Graph TOML contemporaneous setting changed after configuration loading"
        )
    return encoder, affine_scm_flow, temporal_prior, decoder


def print_setup_summary(experiment, train_dataset) -> None:
    """Print the run settings that matter most for reproducibility."""

    config = experiment.config
    print(f"Run directory: {experiment.run_dir}")
    print(f"Device: {experiment.device}")
    print(f"Objective: {config.objective}")
    print(f"Sampling: {config.sample_rate_hz:g} Hz; samples/window: {train_dataset.window_samples}")
    print(
        "Curriculum: "
        "reconstruction_pretrain="
        f"{config.curriculum_reconstruction_pretrain_epochs}, "
        "dynamic_prior_warmup="
        f"{config.curriculum_dynamic_prior_warmup_epochs}, "
        "epsilon_kl_warmup="
        f"{config.curriculum_epsilon_kl_warmup_epochs}, "
        f"full_vae={config.curriculum_full_vae_epochs}, "
        f"masked_target_warmup={config.curriculum_masked_target_warmup_epochs}, "
        "masked_target_finetune="
        f"{config.curriculum_masked_target_finetune_epochs}, "
        f"total={config.total_epochs}, "
        f"best_phase={experiment.best_checkpoint_phase}"
    )
    print(f"Latent dim: {config.latent_dim}")
    print(f"Hidden dim: {config.hidden_dim}")
    print(
        "KL weights: "
        f"z={config.z_kl_weight:g}, epsilon={config.epsilon_kl_weight:g}"
    )
    print(
        "Encoder: "
        f"num_hidden_layers={config.encoder_num_hidden_layers}"
    )
    print(
        "Decoder: "
        f"num_hidden_layers={config.decoder_num_hidden_layers}"
    )
    print(
        "Affine SCM mechanisms: "
        f"num_hidden_layers={config.affine_scm_flow_num_hidden_layers}"
    )
    print(
        "Graph-temporal prior: "
        f"num_hidden_layers={config.temporal_prior_num_hidden_layers}, "
        f"initial_logvar={config.temporal_prior_initial_logvar:g}, "
        f"logvar_bounds=[{config.temporal_prior_min_logvar:g}, "
        f"{config.temporal_prior_max_logvar:g}]"
    )
    if config.masked_reconstruction_enabled:
        print(
            "Masked reconstruction: "
            f"nodes={list(experiment.masked_reconstruction_node_names)}, "
            f"weight={config.masked_reconstruction_weight}, "
            "first_difference_weight="
            f"{config.masked_first_difference_weight:g}, "
            f"target_z_kl_weight={config.masked_target_z_kl_weight:g}, "
            "history=teacher_forced_observed, "
            f"skip_initial={config.masked_reconstruction_skip_initial_window}"
        )
    else:
        print("Masked reconstruction: disabled")
    if config.streaming_evaluation_enabled:
        print(
            "Streaming masked evaluation: "
            f"every={config.streaming_evaluation_every}, "
            f"num_samples={config.streaming_evaluation_num_samples}, "
            f"batch_size={config.streaming_evaluation_batch_size}, "
            f"transition_stride={config.stride_seconds:g}s, "
            "threshold_percentile="
            f"{config.streaming_evaluation_threshold_percentile:g}, "
            f"intervals={list(config.streaming_evaluation_interval_levels)}, "
            f"plot_every={config.streaming_evaluation_plot_every}, "
            f"predictor_stride={train_dataset.stride_samples} samples "
            f"({config.stride_seconds:g}s)"
        )
    else:
        print("Streaming masked evaluation: disabled")
    print(
        "Parameter counts: "
        f"total={experiment.parameter_counts['parameter_count_total']:,}, "
        f"encoder={experiment.parameter_counts['parameter_count_encoder']:,}, "
        "affine_scm_flow="
        f"{experiment.parameter_counts['parameter_count_affine_scm_flow']:,}, "
        "temporal_prior="
        f"{experiment.parameter_counts['parameter_count_temporal_prior']:,}, "
        f"decoder={experiment.parameter_counts['parameter_count_decoder']:,}"
    )
    print(f"Contemporaneous conditioning: {config.contemporaneous}")
    if config.scm_condition_on_regime:
        print(
            "SCM regime conditioning: "
            f"{len(train_dataset.regime_to_id)} regimes, "
            f"embedding_dim={config.scm_regime_embedding_dim}"
        )
    else:
        print("SCM regime conditioning: disabled")
    print(f"Train chunks: {len(train_dataset)}")
    for split, loader in experiment.loaders.items():
        print(f"{split} batches: {len(loader)}")
