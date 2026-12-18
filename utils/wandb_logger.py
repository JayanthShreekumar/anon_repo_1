"""Weights & Biases logging helpers for WR SCM-flow experiments."""

from __future__ import annotations

from typing import Any

import torch

from data.wr_state_space_dataset import ID_TO_REGIME
from utils.plotter import streaming_node_reconstruction_figure
from utils.training import (
    collate_reconstruction_items,
    config_to_jsonable,
    configure_wandb_local_dirs,
    evenly_spaced_dataset_indices,
    normalize_text_list,
)


EPOCH_METRIC_NAMES = (
    "loss",
    "recon_loss",
    "z_kl",
    "epsilon_kl",
    "masked_recon_loss",
    "masked_first_difference_loss",
    "masked_target_z_kl",
)
STREAMING_METRIC_NAMES = (
    "standardized_crps",
    "masked_reconstruction_mse",
    "coverage_90",
)


def _essential_streaming_metrics(metrics: dict) -> dict:
    """Keep checkpoint, accuracy, calibration, and per-sensor CRPS metrics."""

    return {
        key: value
        for key, value in metrics.items()
        if key in STREAMING_METRIC_NAMES or key.endswith("/crps")
    }


def init_wandb(experiment) -> Any | None:
    """Start an optional W&B run and return the run handle."""

    config = experiment.config
    if not config.wandb_enabled:
        return None

    configure_wandb_local_dirs(experiment.run_dir)
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError(
            "wandb is enabled in the TOML, but the wandb package is not installed."
        ) from exc

    init_kwargs: dict[str, Any] = {
        "project": config.wandb_project,
        "name": experiment.run_dir.name,
        "mode": config.wandb_mode,
        "tags": list(config.wandb_tags),
        "config": config_to_jsonable(config),
        "dir": str(experiment.run_dir),
    }
    if config.wandb_entity:
        init_kwargs["entity"] = config.wandb_entity

    wandb_run = wandb.init(**init_kwargs)
    if config.wandb_watch_model:
        assert experiment.encoder is not None
        assert experiment.affine_scm_flow is not None
        assert experiment.temporal_prior is not None
        assert experiment.decoder is not None
        wandb.watch(
            [
                experiment.encoder,
                experiment.affine_scm_flow,
                experiment.temporal_prior,
                experiment.decoder,
            ],
            log="gradients",
            log_freq=max(1, config.log_every),
        )
    return wandb_run


def finish_wandb(experiment) -> None:
    """Finish an active W&B run if one exists."""

    if experiment.wandb_run is not None:
        experiment.wandb_run.finish()
        experiment.wandb_run = None


def log_wandb_metrics(
    experiment,
    split: str,
    metrics: dict[str, float],
    epoch: int,
) -> None:
    """Log epoch-level scalar metrics to W&B."""

    if experiment.wandb_run is None:
        return

    phase = experiment.curriculum_phase(epoch)
    payload = {
        "epoch": epoch,
        "curriculum/phase": phase.name,
        "curriculum/phase_epoch": phase.epoch_in_phase,
        "curriculum/effective_reconstruction_weight": (
            phase.reconstruction_weight
        ),
        "curriculum/effective_z_kl_weight": phase.z_kl_beta,
        "curriculum/effective_epsilon_kl_weight": phase.epsilon_kl_beta,
        "curriculum/effective_masked_reconstruction_weight": (
            phase.masked_reconstruction_weight
        ),
        "curriculum/effective_masked_first_difference_weight": (
            phase.masked_first_difference_weight
        ),
        "curriculum/effective_masked_target_z_kl_weight": (
            phase.masked_target_z_kl_weight
        ),
        **{
            f"{split}/{key}": metrics[key]
            for key in EPOCH_METRIC_NAMES
            if key in metrics
        },
    }
    experiment.wandb_run.log(payload)


def log_wandb_parameter_counts(experiment) -> None:
    """Store static model metadata in the W&B summary, not run history."""

    if experiment.wandb_run is None:
        return
    if not experiment.parameter_counts:
        return

    config = experiment.config
    for key, value in experiment.parameter_counts.items():
        experiment.wandb_run.summary[key] = int(value)
    experiment.wandb_run.summary["latent_dim"] = int(config.latent_dim)
    experiment.wandb_run.summary["encoder_num_hidden_layers"] = int(
        config.encoder_num_hidden_layers
    )
    experiment.wandb_run.summary["decoder_num_hidden_layers"] = int(
        config.decoder_num_hidden_layers
    )
    experiment.wandb_run.summary["affine_scm_flow_num_hidden_layers"] = int(
        config.affine_scm_flow_num_hidden_layers
    )
    experiment.wandb_run.summary["temporal_prior_num_hidden_layers"] = int(
        config.temporal_prior_num_hidden_layers
    )
    experiment.wandb_run.summary["curriculum_total_epochs"] = int(config.total_epochs)
    experiment.wandb_run.summary["curriculum_best_checkpoint_phase"] = (
        experiment.best_checkpoint_phase
    )


def log_wandb_streaming_evaluation(
    experiment,
    result: dict,
    epoch: int,
    include_file_plots: bool,
    rollout_result: dict | None = None,
    rollout_results: dict[str, dict] | None = None,
) -> None:
    """Log predictor metrics, gated threshold sweeps, and optional plots."""

    if experiment.wandb_run is None:
        return

    split = str(result["split"])
    metrics = result["metrics"]
    prefix = f"streaming_{split}"
    essential_metrics = _essential_streaming_metrics(metrics)
    payload = {
        "epoch": epoch,
        **{f"{prefix}/{key}": value for key, value in essential_metrics.items()},
    }

    rollout_results = rollout_results or {}
    for label, threshold_result in rollout_results.items():
        rollout_prefix = f"streaming_rollout_{split}_p{label.replace('.', '_')}"
        payload.update(
            {
                f"{rollout_prefix}/{key}": value
                for key, value in _essential_streaming_metrics(
                    threshold_result["metrics"]
                ).items()
            }
        )

    if split == "test" and rollout_results:
        import wandb

        target_names = tuple(result["target_names"])
        anomaly_columns = [
            "epoch",
            "split",
            "threshold_percentile",
            "persistence_windows",
            *[f"{name}_persistent_flags" for name in target_names],
            "total_node_flags",
            "any_target_flagged_windows",
        ]
        anomaly_table = wandb.Table(columns=anomaly_columns)
        for threshold_result in rollout_results.values():
            for required in threshold_result["persistence_windows"]:
                counts = threshold_result["anomaly_flag_counts"][str(required)]
                anomaly_table.add_data(
                    epoch,
                    split,
                    threshold_result["threshold_percentile"],
                    required,
                    *[counts["by_target"][name] for name in target_names],
                    counts["total_node_flags"],
                    counts["any_target_flagged_windows"],
                )
        payload["01_streaming/test_gated_anomaly_flag_counts"] = anomaly_table

    if include_file_plots:
        if rollout_result is None:
            raise ValueError("Gated rollout results are required for streaming plots")
        import wandb
        from matplotlib import pyplot as plt

        rollout_metrics = rollout_result["metrics"]
        rollout_prefix = f"streaming_rollout_{split}"
        essential_rollout_metrics = _essential_streaming_metrics(rollout_metrics)
        payload.update(
            {
                f"{rollout_prefix}/{key}": value
                for key, value in essential_rollout_metrics.items()
            }
        )

        columns = [
            "epoch",
            "split",
            "node",
            "channels",
            "file",
            "scored_windows",
            "scored_time_samples",
            "reconstruction_plot",
        ]
        target_index = {
            name: index
            for index, name in enumerate(rollout_result["target_names"])
        }
        spec_by_name = {spec.name: spec for spec in experiment.node_specs}
        for node_name in experiment.masked_reconstruction_node_names:
            spec = spec_by_name[node_name]
            channel_names = tuple(spec.channels)
            missing = [name for name in channel_names if name not in target_index]
            if missing:
                raise ValueError(
                    f"Gated rollout is missing channels for node {node_name}: {missing}"
                )
            channel_indices = tuple(target_index[name] for name in channel_names)
            table = wandb.Table(columns=columns)
            for file_result in rollout_result["files"]:
                fig = streaming_node_reconstruction_figure(
                    file_result=file_result,
                    target_indices=channel_indices,
                    channel_names=channel_names,
                    node_name=node_name,
                    split=split,
                    epoch=epoch,
                )
                try:
                    table.add_data(
                        epoch,
                        split,
                        node_name,
                        ", ".join(channel_names),
                        file_result["file"],
                        file_result["scored_windows"],
                        file_result["scored_time_samples"],
                        wandb.Image(fig),
                    )
                finally:
                    plt.close(fig)
            payload[
                f"01_streaming/{split}_{node_name}_gated_reconstruction_files"
            ] = table

    experiment.wandb_run.log(payload)

    # Final test is called once after the selected checkpoint is loaded. Keeping
    # those numbers in the summary makes them easy to retrieve without scanning
    # the run history.
    if split == "test":
        for key, value in essential_metrics.items():
            experiment.wandb_run.summary[f"streaming_test/{key}"] = value
        if rollout_result is not None:
            for key, value in _essential_streaming_metrics(
                rollout_result["metrics"]
            ).items():
                experiment.wandb_run.summary[
                    f"streaming_rollout_test/{key}"
                ] = value
        for label, threshold_result in rollout_results.items():
            for key, value in _essential_streaming_metrics(
                threshold_result["metrics"]
            ).items():
                experiment.wandb_run.summary[
                    f"streaming_rollout_test_p{label.replace('.', '_')}/{key}"
                ] = value


def reconstruction_example_batch(experiment, split: str) -> tuple[dict[str, Any], list[int]]:
    """Build a deterministic plotting minibatch spread across one split."""

    loader = experiment.loaders[split]
    dataset = loader.dataset
    config = experiment.config
    max_examples = max(
        config.wandb_reconstruction_plot_max_chunks,
        config.wandb_reconstruction_table_max_chunks,
    )
    max_examples = min(max_examples, len(dataset))
    if max_examples < 1:
        raise StopIteration

    dataset_indices = evenly_spaced_dataset_indices(len(dataset), max_examples)
    items = [dataset[index] for index in dataset_indices]
    return collate_reconstruction_items(items), dataset_indices


def log_wandb_reconstruction_plot(
    experiment,
    split: str,
    epoch: int,
    force: bool = False,
) -> None:
    """Log Matplotlib original-vs-reconstruction signal plots to W&B."""

    config = experiment.config
    if experiment.wandb_run is None:
        return
    if not config.wandb_log_reconstruction_plots:
        return
    if config.wandb_reconstruction_plot_every <= 0:
        return
    if not force and epoch % config.wandb_reconstruction_plot_every != 0:
        return
    if split not in experiment.loaders:
        return
    if experiment.reconstruction_plot_channel_index is None:
        return

    try:
        batch, dataset_indices = reconstruction_example_batch(experiment, split)
    except StopIteration:
        return

    experiment.require_ready()
    modules = experiment.active_modules()
    previous_modes = [module.training for module in modules]
    for module in modules:
        module.eval()

    try:
        with torch.no_grad():
            phase = experiment.curriculum_phase(epoch)
            outputs = experiment.reconstruct_batch(
                batch,
                compute_masked=(
                    phase.masked_reconstruction_weight > 0.0
                    or phase.masked_first_difference_weight > 0.0
                    or phase.masked_target_z_kl_weight > 0.0
                ),
            )

        dataset = experiment.loaders[split].dataset
        channel_idx = experiment.reconstruction_plot_channel_index
        channel_mean = None
        channel_std = None
        if getattr(dataset, "normalize", False):
            channel_mean = float(dataset.mean[channel_idx])
            channel_std = float(dataset.std[channel_idx])

        fig = None
        table_figs = []
        try:
            from utils.plotter import (
                evenly_spaced_indices,
                reconstruction_chunk_series_figure,
                reconstruction_window_figure,
            )

            fig = reconstruction_window_figure(
                original=outputs["x"],
                reconstructed=outputs["x_recon"],
                channel_index=channel_idx,
                channel_name=config.wandb_reconstruction_plot_channel,
                sample_rate_hz=config.sample_rate_hz,
                split=split,
                epoch=epoch,
                run_ids=batch.get("run_id"),
                center_sec=batch.get("center_sec"),
                channel_mean=channel_mean,
                channel_std=channel_std,
                max_chunks=config.wandb_reconstruction_plot_max_chunks,
                max_windows=config.wandb_reconstruction_plot_max_windows,
                masked_reconstructed=outputs.get("x_masked_recon"),
            )

            import wandb

            reconstruction_key = (
                f"{split}/reconstruction_{config.wandb_reconstruction_plot_channel}"
            )
            image = wandb.Image(fig)
            log_payload = {
                "epoch": epoch,
                reconstruction_key: image,
            }

            if config.wandb_reconstruction_table_max_chunks > 0:
                table = wandb.Table(
                    columns=[
                        "epoch",
                        "split",
                        "dataset_chunk_index",
                        "batch_chunk_index",
                        "run_id",
                        "center_start_sec",
                        "center_end_sec",
                        "plot",
                    ]
                )
                table_chunks = min(
                    config.wandb_reconstruction_table_max_chunks,
                    int(outputs["x"].shape[0]),
                )
                table_chunk_indices = evenly_spaced_indices(
                    int(outputs["x"].shape[0]),
                    table_chunks,
                )
                run_ids = normalize_text_list(
                    batch.get("run_id"),
                    int(outputs["x"].shape[0]),
                )
                centers = batch.get("center_sec")
                for chunk_idx in table_chunk_indices:
                    center_start = None
                    center_end = None
                    if isinstance(centers, torch.Tensor):
                        center_start = float(centers[chunk_idx, 0])
                        center_end = float(centers[chunk_idx, -1])
                    chunk_fig = reconstruction_chunk_series_figure(
                        original=outputs["x"],
                        reconstructed=outputs["x_recon"],
                        channel_index=channel_idx,
                        channel_name=config.wandb_reconstruction_plot_channel,
                        sample_rate_hz=config.sample_rate_hz,
                        split=split,
                        epoch=epoch,
                        chunk_index=chunk_idx,
                        run_id=run_ids[chunk_idx],
                        dataset_index=int(dataset_indices[chunk_idx]),
                        center_sec=centers if isinstance(centers, torch.Tensor) else None,
                        channel_mean=channel_mean,
                        channel_std=channel_std,
                        max_windows=config.wandb_reconstruction_table_max_windows,
                        masked_reconstructed=outputs.get("x_masked_recon"),
                    )
                    table_figs.append(chunk_fig)
                    table.add_data(
                        epoch,
                        split,
                        int(dataset_indices[chunk_idx]),
                        int(chunk_idx),
                        run_ids[chunk_idx],
                        center_start,
                        center_end,
                        wandb.Image(chunk_fig),
                    )

                log_payload[
                    "01_reconstructions/"
                    f"{split}_{config.wandb_reconstruction_plot_channel}_chunk_table"
                ] = table

            experiment.wandb_run.log(log_payload)
        finally:
            if fig is not None:
                from matplotlib import pyplot as plt

                plt.close(fig)
                for chunk_fig in table_figs:
                    plt.close(chunk_fig)
    finally:
        for module, was_training in zip(modules, previous_modes, strict=True):
            module.train(mode=was_training)


def collect_latent_plot_data(experiment, split: str) -> dict[str, Any]:
    """Collect latent diagnostics for the configured node."""

    if (
        experiment.latent_plot_node_index is None
        or experiment.latent_plot_channel_index is None
    ):
        raise RuntimeError("Latent plotting metadata was not initialized.")

    loader = experiment.loaders[split]
    dataset = loader.dataset
    config = experiment.config
    if config.wandb_latent_plot_max_chunks == 0:
        dataset_indices = list(range(len(dataset)))
    else:
        dataset_indices = evenly_spaced_dataset_indices(
            len(dataset),
            config.wandb_latent_plot_max_chunks,
        )
    if not dataset_indices:
        raise StopIteration

    latents = []
    regimes = []
    raw_values = []
    reconstruction_errors = []
    centers = []
    run_ids = []
    batch_size = max(1, config.batch_size)
    channel_idx = experiment.latent_plot_channel_index

    for start in range(0, len(dataset_indices), batch_size):
        item_indices = dataset_indices[start : start + batch_size]
        items = [dataset[index] for index in item_indices]
        batch = collate_reconstruction_items(items)
        outputs = experiment.reconstruct_batch(
            batch,
            sample_epsilon=False,
            compute_masked=False,
        )

        node_mu = outputs["mu_z"][:, :, experiment.latent_plot_node_index, :].detach().cpu()
        x_true = outputs["x"][:, :, channel_idx, :].detach().cpu()
        x_recon = outputs["x_recon"][:, :, channel_idx, :].detach().cpu()
        if getattr(dataset, "normalize", False):
            channel_mean = float(dataset.mean[channel_idx])
            channel_std = float(dataset.std[channel_idx])
            x_true = x_true * channel_std + channel_mean
            x_recon = x_recon * channel_std + channel_mean

        raw_window_mean = x_true.mean(dim=-1)
        raw_window_mae = (x_recon - x_true).abs().mean(dim=-1)

        latents.append(node_mu.reshape(-1, node_mu.shape[-1]))
        regimes.append(batch["regime"].reshape(-1))
        raw_values.append(raw_window_mean.reshape(-1))
        reconstruction_errors.append(raw_window_mae.reshape(-1))
        centers.append(batch["center_sec"].reshape(-1))

        batch_run_ids = normalize_text_list(batch.get("run_id"), int(node_mu.shape[0]))
        for run_id in batch_run_ids:
            run_ids.extend([run_id] * int(node_mu.shape[1]))

    return {
        "latents": torch.cat(latents, dim=0),
        "regimes": torch.cat(regimes, dim=0),
        "raw_values": torch.cat(raw_values, dim=0),
        "reconstruction_errors": torch.cat(reconstruction_errors, dim=0),
        "run_ids": run_ids,
        "center_sec": torch.cat(centers, dim=0),
    }


def log_wandb_latent_plots(
    experiment,
    split: str,
    epoch: int,
    force: bool = False,
) -> None:
    """Log PCA latent-space diagnostics for the configured node."""

    config = experiment.config
    if experiment.wandb_run is None:
        return
    if not config.wandb_log_latent_plots:
        return
    if config.wandb_latent_plot_every <= 0:
        return
    if not force and epoch % config.wandb_latent_plot_every != 0:
        return
    if split not in experiment.loaders:
        return
    if (
        experiment.latent_plot_node_index is None
        or experiment.latent_plot_channel_index is None
        or experiment.latent_plot_channel_name is None
    ):
        return

    experiment.require_ready()
    modules = experiment.active_modules()
    previous_modes = [module.training for module in modules]
    for module in modules:
        module.eval()

    figures = {}
    try:
        with torch.no_grad():
            latent_data = collect_latent_plot_data(experiment, split)

        from utils.plotter import latent_diagnostic_figures

        node_name = config.wandb_latent_plot_node
        figures = latent_diagnostic_figures(
            latents=latent_data["latents"],
            regimes=latent_data["regimes"],
            raw_values=latent_data["raw_values"],
            reconstruction_errors=latent_data["reconstruction_errors"],
            run_ids=latent_data["run_ids"],
            center_sec=latent_data["center_sec"],
            split=split,
            epoch=epoch,
            node_name=node_name,
            raw_value_name=f"mean raw {experiment.latent_plot_channel_name}",
            error_name=f"raw MAE {experiment.latent_plot_channel_name}",
            regime_names=ID_TO_REGIME,
        )

        import wandb

        payload: dict[str, Any] = {"epoch": epoch}
        for plot_name, fig in figures.items():
            payload[f"02_latents/{split}_{node_name}_{plot_name}"] = wandb.Image(fig)
        experiment.wandb_run.log(payload)
    finally:
        if figures:
            from matplotlib import pyplot as plt

            for fig in figures.values():
                plt.close(fig)
        for module, was_training in zip(modules, previous_modes, strict=True):
            module.train(mode=was_training)
