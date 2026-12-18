"""Training pipeline for the WR direct-noise state-space ICM-VAE.

The active training path is:

    x windows
      -> NodeWindowEncoder
      -> q_phi(epsilon | x)
      -> sampled epsilon by reparameterization
      -> AffineSCMFlow.forward_from_epsilon(epsilon) -> causal z
      -> NodeWindowDecoder(z) for reconstruction
      -> GraphTemporalPrior(z history, parents) for the dynamic z KL

"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import torch
from torch import nn

from utils.checkpointing import append_history, load_checkpoint, save_checkpoint
from utils.wandb_logger import (
    finish_wandb,
    log_wandb_latent_plots,
    log_wandb_metrics,
    log_wandb_reconstruction_plot,
    log_wandb_streaming_evaluation,
)
from utils.masked_reconstruction_eval import MaskedReconstructionEvaluator
from utils.streaming_evaluation import (
    GATED_PERSISTENCE_WINDOWS,
    GATED_THRESHOLD_PERCENTILES,
    evaluate_gated_rollout_split,
    evaluate_streaming_split,
)
from utils.wr_scm_flow_batch import (
    compute_step_metrics,
    reconstruct_batch as reconstruct_batch_tensors,
)
from utils.wr_scm_flow_config import WRSCMFlowConfig
from utils.wr_scm_flow_setup import setup_experiment
from models import (
    AffineSCMFlow,
    GraphTemporalPrior,
    NodeSpec,
    NodeWindowDecoder,
    NodeWindowEncoder,
)
from utils.curriculum import (
    CurriculumPhase,
    checkpoint_metrics_are_comparable,
    curriculum_phase_for_epoch,
    final_curriculum_phase_name,
)
from utils.training import (
    MetricAccumulator,
    choose_device,
    format_batch,
    format_epoch,
    format_phase_start,
    make_run_dir,
    set_module_trainable,
    tensorless_metrics,
    write_json,
)


class WRSCMFlowExperiment:
    """End-to-end trainer for the direct-noise state-space ICM-VAE."""

    def __init__(self, config: WRSCMFlowConfig, raw_config: dict[str, Any]) -> None:
        self.config = config
        self.raw_config = deepcopy(raw_config)
        self.device = choose_device(config.device)
        self.run_dir = make_run_dir(config.output_dir, config.run_name)
        self.loader_generator = torch.Generator()

        self.loaders: dict[str, torch.utils.data.DataLoader] = {}
        self.encoder: NodeWindowEncoder | None = None
        self.affine_scm_flow: AffineSCMFlow | None = None
        self.temporal_prior: GraphTemporalPrior | None = None
        self.decoder: NodeWindowDecoder | None = None
        self.node_specs: list[NodeSpec] = []
        self.optimizer: torch.optim.Optimizer | None = None
        self.model_parameters: list[nn.Parameter] = []
        self.parameter_counts: dict[str, int] = {}
        self.best_val_loss = float("inf")
        self.best_streaming_val_crps = float("inf")
        self.best_checkpoint_phase = final_curriculum_phase_name(config)
        self.wandb_run: Any | None = None
        self.reconstruction_plot_channel_index: int | None = None
        self.latent_plot_node_index: int | None = None
        self.latent_plot_channel_index: int | None = None
        self.latent_plot_channel_name: str | None = None
        self.masked_reconstruction_node_names: tuple[str, ...] = ()
        self.masked_reconstruction_channel_indices: tuple[int, ...] = ()
        self.streaming_evaluator: MaskedReconstructionEvaluator | None = None

    def setup(self) -> None:
        """Build dataloaders, models, optimizer, and run metadata."""

        setup_experiment(self)

    def fit(self) -> dict[str, float]:
        """Run training, validation, and final testing."""

        if not self.loaders:
            self.setup()

        final_metrics: dict[str, float] = {}
        previous_phase_name = ""
        for epoch in range(1, self.config.total_epochs + 1):
            phase = self.curriculum_phase(epoch)
            if phase.name != previous_phase_name:
                print(format_phase_start(epoch, phase))
                previous_phase_name = phase.name

            train_metrics = self.run_epoch(
                self.config.train_split,
                epoch,
                train=True,
                phase=phase,
            )
            append_history(self, epoch, self.config.train_split, train_metrics)
            log_wandb_metrics(self, self.config.train_split, train_metrics, epoch)
            save_checkpoint(self, "checkpoint_last.pt", epoch, train_metrics)

            should_eval = "val" in self.loaders and (
                epoch == self.config.total_epochs
                or (
                    self.config.eval_every > 0
                    and epoch % self.config.eval_every == 0
                )
            )
            if should_eval:
                val_metrics = self.run_epoch("val", epoch, train=False, phase=phase)
                append_history(self, epoch, "val", val_metrics)
                log_wandb_metrics(self, "val", val_metrics, epoch)
                log_wandb_reconstruction_plot(self, "val", epoch)
                log_wandb_latent_plots(self, "val", epoch)
                final_metrics = val_metrics
                can_update_best = (
                    checkpoint_metrics_are_comparable(self.config, phase)
                    and val_metrics["loss"] < self.best_val_loss
                )
                if self.config.save_best and can_update_best:
                    self.best_val_loss = val_metrics["loss"]
                    save_checkpoint(
                        self,
                        "checkpoint_best_loss.pt",
                        epoch,
                        val_metrics,
                    )
                    if self.wandb_run is not None:
                        self.wandb_run.summary["best_val_loss"] = self.best_val_loss

            should_stream_val = (
                self.config.streaming_evaluation_enabled
                and "val" in self.loaders
                and (
                    epoch == self.config.total_epochs
                    or (
                        self.config.streaming_evaluation_every > 0
                        and epoch % self.config.streaming_evaluation_every == 0
                    )
                )
            )
            if should_stream_val:
                streaming_result = self.run_streaming_evaluation(
                    split="val",
                    epoch=epoch,
                    include_file_plots=False,
                )
                # Checkpoint selection must not let large-unit RPM CRPS drown
                # out pressure, duration, fuel, or EGT. Physical CRPS remains
                # logged per channel; this aggregate is train-standardized.
                streaming_crps = float(
                    streaming_result["metrics"]["standardized_crps"]
                )
                can_update_streaming_best = (
                    checkpoint_metrics_are_comparable(self.config, phase)
                    and streaming_crps < self.best_streaming_val_crps
                )
                if self.config.save_best and can_update_streaming_best:
                    self.best_streaming_val_crps = streaming_crps
                    save_checkpoint(
                        self,
                        "checkpoint_best_streaming_crps.pt",
                        epoch,
                        streaming_result["metrics"],
                    )
                    if self.wandb_run is not None:
                        self.wandb_run.summary["best_streaming_val_crps"] = (
                            self.best_streaming_val_crps
                        )

            print(format_epoch(epoch, train_metrics, final_metrics, phase))

        # Streaming CRPS is the deployment objective for masked anomaly scoring,
        # so it selects the checkpoint used for final test evaluation. The
        # validation-loss checkpoint remains available for reconstruction/ELBO
        # comparisons and is the fallback when streaming evaluation is disabled.
        if self.config.save_best:
            streaming_checkpoint = (
                self.run_dir / "checkpoint_best_streaming_crps.pt"
            )
            loss_checkpoint = self.run_dir / "checkpoint_best_loss.pt"
            selected_checkpoint = (
                streaming_checkpoint
                if streaming_checkpoint.exists()
                else loss_checkpoint
            )
            if selected_checkpoint.exists():
                load_checkpoint(self, selected_checkpoint)
                print(f"Loaded for final test: {selected_checkpoint.name}")

        if "test" in self.loaders:
            final_epoch = self.config.total_epochs
            final_phase = self.curriculum_phase(final_epoch)
            test_metrics = self.run_epoch(
                "test",
                final_epoch,
                train=False,
                phase=final_phase,
            )
            append_history(self, final_epoch, "test", test_metrics)
            log_wandb_metrics(self, "test", test_metrics, final_epoch)
            log_wandb_reconstruction_plot(self, "test", final_epoch, force=True)
            log_wandb_latent_plots(self, "test", final_epoch, force=True)
            write_json(self.run_dir / "test_metrics.json", test_metrics)
            if self.config.streaming_evaluation_enabled:
                self.run_streaming_evaluation(
                    split="test",
                    epoch=final_epoch,
                    include_file_plots=(
                        self.config.streaming_evaluation_plot_every > 0
                    ),
                )
            finish_wandb(self)
            return test_metrics

        finish_wandb(self)
        return final_metrics or train_metrics

    def run_epoch(
        self,
        split: str,
        epoch: int,
        train: bool,
        phase: CurriculumPhase,
    ) -> dict[str, float]:
        """Run one train/eval pass over one split."""

        self.require_ready()
        loader = self.loaders[split]
        if train:
            self.apply_curriculum_trainability(phase)
            self.apply_curriculum_module_modes(phase)
        else:
            for module in self.active_modules():
                module.eval()

        limit = self.config.max_train_batches if train else self.config.max_eval_batches
        totals = MetricAccumulator()

        for batch_idx, batch in enumerate(loader, start=1):
            if limit > 0 and batch_idx > limit:
                break

            if train:
                assert self.optimizer is not None
                self.optimizer.zero_grad(set_to_none=True)
                metrics = self.step(batch, epoch=epoch, train=train, phase=phase)
                metrics["loss_tensor"].backward()
                if self.config.grad_clip_norm > 0:
                    nn.utils.clip_grad_norm_(
                        self.model_parameters,
                        self.config.grad_clip_norm,
                    )
                self.optimizer.step()
            else:
                with torch.no_grad():
                    metrics = self.step(batch, epoch=epoch, train=train, phase=phase)

            batch_size = int(batch["x"].shape[0])
            totals.update(tensorless_metrics(metrics), batch_size)

            if train and self.config.log_every > 0 and batch_idx % self.config.log_every == 0:
                running_metrics = totals.mean()
                print(format_batch(epoch, split, batch_idx, len(loader), running_metrics, phase))

        return totals.mean()

    def run_streaming_evaluation(
        self,
        split: str,
        epoch: int,
        include_file_plots: bool,
    ) -> dict:
        """Evaluate clean predictor quality and test-only gated rollout.

        Validation calls this after configured training epochs. Test calls it
        once, after the selected checkpoint is loaded. Teacher-forced metrics
        remain the checkpoint-selection objective. Only test applies calibrated
        gating or creates streaming W&B plots.
        """

        self.require_ready()
        if self.streaming_evaluator is None:
            self.streaming_evaluator = MaskedReconstructionEvaluator.from_experiment(
                self
            )

        result = evaluate_streaming_split(
            evaluator=self.streaming_evaluator,
            split=split,
            num_samples=self.config.streaming_evaluation_num_samples,
            batch_size=self.config.streaming_evaluation_batch_size,
            interval_levels=self.config.streaming_evaluation_interval_levels,
            # Validation uses common random numbers across epochs. Test receives
            # a disjoint but equally reproducible epsilon stream.
            seed_offset=0 if split == "val" else 100_000,
        )

        rollout_results: dict[str, dict] = {}
        should_plot_rollout = (
            split == "test"
            and include_file_plots
            and self.wandb_run is not None
        )
        rollout_percentiles = (
            GATED_THRESHOLD_PERCENTILES if split == "test" else ()
        )
        if rollout_percentiles:
            calibrations = self.streaming_evaluator.calibrate_validation_thresholds(
                percentile=rollout_percentiles,
                num_samples=self.config.streaming_evaluation_num_samples,
                batch_size=self.config.streaming_evaluation_batch_size,
                interval_levels=self.config.streaming_evaluation_interval_levels,
            )
            for percentile in rollout_percentiles:
                label = f"{percentile:g}"
                calibration = calibrations[label]
                rollout_results[label] = evaluate_gated_rollout_split(
                    evaluator=self.streaming_evaluator,
                    split=split,
                    window_gate_thresholds=calibration[
                        "window_gate_thresholds"
                    ],
                    threshold_percentile=percentile,
                    persistence_windows=GATED_PERSISTENCE_WINDOWS,
                    num_samples=self.config.streaming_evaluation_num_samples,
                    interval_levels=self.config.streaming_evaluation_interval_levels,
                    # Use the same draws for fair threshold comparisons and to
                    # match the deterministic per-file evaluation stream.
                    seed_offset=10_000,
                )

        plot_rollout_result = None
        if should_plot_rollout and rollout_results:
            preferred = f"{self.config.streaming_evaluation_threshold_percentile:g}"
            plot_rollout_result = rollout_results.get(
                preferred,
                next(iter(rollout_results.values())),
            )
        log_wandb_streaming_evaluation(
            self,
            result=result,
            epoch=epoch,
            include_file_plots=should_plot_rollout,
            rollout_result=plot_rollout_result,
            rollout_results=rollout_results,
        )

        # Persist compact scalars and per-file summaries without serializing the
        # potentially large waveform arrays used only for W&B figures.
        summary = {
            "epoch": epoch,
            "evaluation_mode": result["evaluation_mode"],
            "contemporaneous": self.config.contemporaneous,
            "split": split,
            "stride_samples": result["stride_samples"],
            "stride_seconds": result["stride_seconds"],
            "window_samples": result["window_samples"],
            "num_samples": result["num_samples"],
            "interval_levels": list(result["interval_levels"]),
            "target_names": list(result["target_names"]),
            "metrics": result["metrics"],
            "files": [
                {
                    "file": item["file"],
                    "scored_windows": item["scored_windows"],
                    "scored_time_samples": item["scored_time_samples"],
                    "trailing_unscored_samples": item[
                        "trailing_unscored_samples"
                    ],
                    "metrics": item["metrics"],
                }
                for item in result["files"]
            ],
            "gated_rollouts": {
                label: {
                    "evaluation_mode": rollout["evaluation_mode"],
                    "contemporaneous": self.config.contemporaneous,
                    "threshold_percentile": rollout["threshold_percentile"],
                    "window_gate_thresholds": rollout[
                        "window_gate_thresholds"
                    ],
                    "persistence_windows": list(rollout["persistence_windows"]),
                    "anomaly_flag_counts": rollout["anomaly_flag_counts"],
                    "metrics": rollout["metrics"],
                    "files": [
                        {
                            "file": item["file"],
                            "scored_windows": item["scored_windows"],
                            "scored_time_samples": item["scored_time_samples"],
                            "trailing_unscored_samples": item[
                                "trailing_unscored_samples"
                            ],
                            "anomaly_flag_counts": item[
                                "anomaly_flag_counts"
                            ],
                            "metrics": item["metrics"],
                        }
                        for item in rollout["files"]
                    ],
                }
                for label, rollout in rollout_results.items()
            },
        }
        write_json(self.run_dir / f"streaming_{split}_metrics.json", summary)
        print(
            f"streaming_{split}: CRPS={result['metrics']['crps']:.6f} "
            f"masked_MSE={result['metrics']['masked_reconstruction_mse']:.6f} "
            f"coverage50={result['metrics']['coverage_50']:.4f} "
            f"coverage90={result['metrics']['coverage_90']:.4f}"
        )
        return result

    def reconstruct_batch(
        self,
        batch: dict[str, Any],
        sample_epsilon: bool = False,
        compute_masked: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Return reconstruction tensors for one minibatch."""

        return reconstruct_batch_tensors(
            self,
            batch,
            sample_epsilon=sample_epsilon,
            compute_masked=compute_masked,
        )

    def step(
        self,
        batch: dict[str, torch.Tensor],
        epoch: int,
        train: bool,
        phase: CurriculumPhase,
    ) -> dict[str, torch.Tensor | float]:
        """Forward one minibatch and compute scalar training metrics."""

        metrics = compute_step_metrics(self, batch, train=train, phase=phase)
        assert torch.isfinite(metrics["loss_tensor"]), (
            f"Non-finite tensor=loss; epoch={epoch}; phase={phase.name}; files={batch['run_id']}"
        )
        return metrics

    def curriculum_phase(self, epoch: int) -> CurriculumPhase:
        """Return the configured phase for a one-based epoch index."""

        return curriculum_phase_for_epoch(self.config, epoch)

    def apply_curriculum_trainability(self, phase: CurriculumPhase) -> None:
        """Freeze/unfreeze modules for the active curriculum phase.

        Freezing is done with `requires_grad`, not by rebuilding the optimizer.
        AdamW can keep its state for all parameters while frozen modules simply
        receive no gradients.
        """

        self.require_ready()
        assert self.encoder is not None
        assert self.affine_scm_flow is not None
        assert self.temporal_prior is not None
        assert self.decoder is not None

        set_module_trainable(self.encoder, phase.train_encoder)
        set_module_trainable(
            self.affine_scm_flow,
            phase.train_affine_scm_flow,
        )
        set_module_trainable(self.temporal_prior, phase.train_temporal_prior)
        if phase.train_masked_target_transitions_only:
            # Phase 5 keeps the Phase-4 latent coordinate system fixed. Freeze
            # every prior mechanism, then train only the active predictor for
            # each configured masked target.
            set_module_trainable(self.temporal_prior, False)
            mechanisms = (
                self.temporal_prior.transition_mechanisms
                if self.temporal_prior.temporal_self_edges
                else self.temporal_prior.initial_mechanisms
            )
            for node_name in self.masked_reconstruction_node_names:
                set_module_trainable(mechanisms[node_name], True)
        set_module_trainable(self.decoder, phase.train_decoder)

    def apply_curriculum_module_modes(self, phase: CurriculumPhase) -> None:
        """Put trainable modules in train mode and frozen modules in eval mode."""

        self.require_ready()
        assert self.encoder is not None
        assert self.affine_scm_flow is not None
        assert self.temporal_prior is not None
        assert self.decoder is not None

        self.encoder.train(mode=phase.train_encoder)
        self.affine_scm_flow.train(mode=phase.train_affine_scm_flow)
        self.temporal_prior.train(mode=phase.train_temporal_prior)
        if phase.train_masked_target_transitions_only:
            self.temporal_prior.eval()
            mechanisms = (
                self.temporal_prior.transition_mechanisms
                if self.temporal_prior.temporal_self_edges
                else self.temporal_prior.initial_mechanisms
            )
            for node_name in self.masked_reconstruction_node_names:
                mechanisms[node_name].train()
        self.decoder.train(mode=phase.train_decoder)

    def active_modules(self) -> tuple[nn.Module, ...]:
        """Return modules participating in the current objective."""

        self.require_ready()
        assert self.encoder is not None
        assert self.affine_scm_flow is not None
        assert self.temporal_prior is not None
        assert self.decoder is not None
        return (
            self.encoder,
            self.affine_scm_flow,
            self.temporal_prior,
            self.decoder,
        )

    def require_ready(self) -> None:
        missing_common = (
            not self.loaders
            or self.encoder is None
            or self.affine_scm_flow is None
            or self.temporal_prior is None
            or self.decoder is None
        )
        if missing_common:
            raise RuntimeError("Experiment is not set up. Call setup() first.")
