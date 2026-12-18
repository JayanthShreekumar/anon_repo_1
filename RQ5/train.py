"""DAMADICS training -> nominal validation -> best-checkpoint nominal testing.

The PIC-VAE batch losses, optimizer steps and staged curriculum are inherited
unchanged. This module supplies DAMADICS data, reproducible run snapshots,
nominal streaming evaluation and W&B logging without WR regime dependencies.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import shutil

import numpy as np
import torch
from torch.utils.data import DataLoader

from exp.wr_scm_flow_experiment import WRSCMFlowExperiment
from main import load_toml_config
from models import load_node_specs
from utils.checkpointing import append_history, load_checkpoint_config
from utils.curriculum import checkpoint_metrics_are_comparable
from utils.plotter import latent_diagnostic_figures
from utils.training import config_to_jsonable, format_epoch, format_phase_start, seed_worker, set_seed, write_json
from utils.wandb_logger import (
    collect_latent_plot_data, finish_wandb, init_wandb, log_wandb_metrics,
    log_wandb_parameter_counts, log_wandb_reconstruction_plot,
)
from utils.wr_scm_flow_config import load_experiment_config, save_run_config
from utils.wr_scm_flow_setup import (
    build_models_and_optimizer, configure_plot_indices, print_setup_summary,
    resolve_masked_reconstruction_targets,
)

from .data import DEFAULT_CONFIG, ROOT, make_damadics_datasets
from .evaluate import DamadicsEvaluator, MODULE_NAMES, log_results, save_results


class DamadicsExperiment(WRSCMFlowExperiment):
    """Reuse the existing PIC-VAE optimization and curriculum implementation."""

    def setup(self) -> None:
        config = self.config
        assert config.save_best and config.streaming_evaluation_enabled
        assert config.masked_reconstruction_enabled and config.masked_reconstruction_use_observed_target_history
        assert config.chunk_length >= 2 and not config.scm_condition_on_regime
        assert config.max_train_batches >= 0 and config.max_eval_batches >= 0
        set_seed(config.seed, config.deterministic)
        self.loader_generator.manual_seed(config.seed)
        self.run_dir.mkdir(parents=True, exist_ok=False)

        # Freeze membership as well as TOML settings: editing the source split
        # lists after training must never change checkpoint evaluation.
        source_splits = Path(self.raw_config["data"]["split_dir"])
        saved_splits = self.run_dir / "splits"
        saved_splits.mkdir()
        self.split_files = {}
        for split in ("train", "val", "test", "anomaly"):
            source = source_splits / f"{split}.txt"
            self.split_files[split] = source.read_text().splitlines()
            shutil.copyfile(source, saved_splits / source.name)
        self.raw_config["data"]["split_dir"] = str(saved_splits)
        self.config = save_run_config(config, self.raw_config, self.run_dir / "graph.toml")
        config = self.config
        write_json(self.run_dir / "config.json", config_to_jsonable(config))

        self.datasets = make_damadics_datasets(config.graph_path)
        train = self.datasets["train"]
        # Chunk losses remain comparable to training. Streaming evaluation uses
        # the same underlying arrays, with state carried across the full file.
        self.loaders = {
            split: DataLoader(dataset.as_chunks(config.chunk_length, config.regular_chunk_stride),
                              batch_size=config.batch_size, shuffle=split == "train" and config.shuffle_train,
                              num_workers=config.num_workers, worker_init_fn=seed_worker,
                              generator=torch.Generator().manual_seed(config.seed))
            for split, dataset in self.datasets.items()
        }
        self.normalization = {
            "actuator": self.raw_config["data"]["actuator"], "channels": list(train.channels),
            "normalize": train.normalize, "mean": train.mean.tolist(), "std": train.std.tolist(),
            "window_samples": train.window_samples, "stride_samples": train.stride_samples,
        }
        write_json(self.run_dir / "normalization.json", self.normalization)
        self.node_specs = load_node_specs(config.graph_path, list(train.channels))
        self.masked_reconstruction_node_names, self.masked_reconstruction_channel_indices = (
            resolve_masked_reconstruction_targets(config, self.node_specs)
        )
        configure_plot_indices(self, train, self.node_specs)
        build_models_and_optimizer(self, train, self.node_specs)
        self.wandb_run = init_wandb(self)
        if self.wandb_run is not None:
            self.wandb_run.config.update({"damadics": self.raw_config["data"],
                                          "graph": self.raw_config["graph"],
                                          "split_files": self.split_files})
        log_wandb_parameter_counts(self)
        print_setup_summary(self, train)
        for split, dataset in self.datasets.items():
            print(f"{split}: {len(dataset.files)} files; {len(dataset.files) * 24} recorded hours")

    def save_checkpoint(self, filename: str, epoch: int, metrics: dict) -> None:
        assert load_toml_config(self.config.graph_path) == self.raw_config, "Run TOML changed"
        torch.save({
            "epoch": epoch, "curriculum_phase": asdict(self.curriculum_phase(epoch)),
            "metrics": metrics, "config": config_to_jsonable(self.config),
            "graph_config": self.raw_config, "normalization": self.normalization,
            "split_files": self.split_files, "optimizer": self.optimizer.state_dict(),
            **{name: getattr(self, name).state_dict() for name in MODULE_NAMES},
        }, self.run_dir / filename)

    def run_streaming_evaluation(self, split: str, epoch: int, include_file_plots: bool) -> dict:
        if self.streaming_evaluator is None:
            self.streaming_evaluator = DamadicsEvaluator(
                self.config, {name: getattr(self, name) for name in MODULE_NAMES},
                self.normalization, self.datasets,
            )
        result = self.streaming_evaluator.evaluate(split)
        directory = self.run_dir / f"streaming_{split}"
        save_results(result, directory, epoch, traces=split == "test", plots=include_file_plots)
        log_results(self.wandb_run, result, directory, epoch, plots=include_file_plots)
        print(f"streaming_{split}: standardized CRPS={result['metrics']['standardized_crps']:.6f}; "
              f"scored samples={result['metrics']['scored_time_samples']}")
        return result

    @torch.no_grad()
    def log_diagnostics(self, split: str, epoch: int, *, force: bool = False) -> None:
        log_wandb_reconstruction_plot(self, split, epoch, force=force)
        config = self.config
        if self.wandb_run is None or not config.wandb_log_latent_plots:
            return
        every = config.wandb_latent_plot_every
        if every <= 0 or not force and epoch % every:
            return
        import wandb
        from matplotlib import pyplot as plt

        for module in self.active_modules():
            module.eval()
        values = collect_latent_plot_data(self, split)
        figures = latent_diagnostic_figures(
            values["latents"], values["regimes"], values["raw_values"],
            values["reconstruction_errors"], values["run_ids"], values["center_sec"],
            split, epoch, config.wandb_latent_plot_node,
            f"mean raw {self.latent_plot_channel_name}", f"raw MAE {self.latent_plot_channel_name}",
            regime_names={0: "background"},
        )
        self.wandb_run.log({"epoch": epoch, **{
            f"02_latents/{split}_{config.wandb_latent_plot_node}_{name}": wandb.Image(fig)
            for name, fig in figures.items()
        }})
        for fig in figures.values():
            plt.close(fig)

    def fit(self) -> dict:
        """Choose weights using validation only; test once after selection."""
        try:
            self.setup()
            previous_phase, val_metrics = "", {}
            for epoch in range(1, self.config.total_epochs + 1):
                phase = self.curriculum_phase(epoch)
                if phase.name != previous_phase:
                    print(format_phase_start(epoch, phase))
                    previous_phase = phase.name
                train_metrics = self.run_epoch("train", epoch, train=True, phase=phase)
                append_history(self, epoch, "train", train_metrics)
                log_wandb_metrics(self, "train", train_metrics, epoch)
                # Keep the exact failing epoch available if validation aborts.
                self.save_checkpoint("checkpoint_last.pt", epoch, train_metrics)
                comparable = checkpoint_metrics_are_comparable(self.config, phase)
                last = epoch == self.config.total_epochs
                every = self.config.eval_every
                if last or every > 0 and epoch % every == 0:
                    val_metrics = self.run_epoch("val", epoch, train=False, phase=phase)
                    append_history(self, epoch, "val", val_metrics)
                    log_wandb_metrics(self, "val", val_metrics, epoch)
                    self.log_diagnostics("val", epoch)
                    if comparable and val_metrics["loss"] < self.best_val_loss:
                        self.best_val_loss = val_metrics["loss"]
                        self.save_checkpoint("checkpoint_best_loss.pt", epoch, val_metrics)
                        if self.wandb_run is not None:
                            self.wandb_run.summary["best_val_loss"] = self.best_val_loss
                every = self.config.streaming_evaluation_every
                if last or every > 0 and epoch % every == 0:
                    plot_every = self.config.streaming_evaluation_plot_every
                    result = self.run_streaming_evaluation(
                        "val", epoch, include_file_plots=plot_every > 0 and epoch % plot_every == 0
                    )
                    score = float(result["metrics"]["standardized_crps"])
                    assert np.isfinite(score)
                    append_history(self, epoch, "streaming_val", result["metrics"])
                    if comparable and score < self.best_streaming_val_crps:
                        self.best_streaming_val_crps = score
                        self.save_checkpoint("checkpoint_best_streaming_crps.pt", epoch, result["metrics"])
                        if self.wandb_run is not None:
                            self.wandb_run.summary["best_streaming_val_crps"] = score
                print(format_epoch(epoch, train_metrics, val_metrics, phase))

            # No fallback to last/reconstruction weights: the selected masked
            # predictor must have a valid comparable validation checkpoint.
            selected = self.run_dir / "checkpoint_best_streaming_crps.pt"
            assert selected.is_file(), "No eligible validation-CRPS checkpoint was saved"
            checkpoint = torch.load(selected, map_location=self.device, weights_only=True)
            assert load_checkpoint_config(checkpoint, self.config.graph_path) == self.config
            assert checkpoint["normalization"] == self.normalization
            for name in MODULE_NAMES:
                getattr(self, name).load_state_dict(checkpoint[name])
            epoch = checkpoint["epoch"]
            print(f"Selected epoch {epoch}: {selected}")
            test_metrics = self.run_epoch("test", epoch, train=False, phase=self.curriculum_phase(epoch))
            append_history(self, epoch, "test", test_metrics)
            log_wandb_metrics(self, "test", test_metrics, epoch)
            self.log_diagnostics("test", epoch, force=True)
            write_json(self.run_dir / "test_metrics.json", test_metrics)
            result = self.run_streaming_evaluation(
                "test", epoch, include_file_plots=self.config.streaming_evaluation_plot_every > 0
            )
            append_history(self, epoch, "streaming_test", result["metrics"])
            write_json(self.run_dir / "selection.json", {
                "checkpoint": str(selected), "epoch": epoch,
                "validation_standardized_crps": self.best_streaming_val_crps,
            })
            if self.wandb_run is not None:
                self.wandb_run.summary["selected_epoch"] = epoch
                self.wandb_run.summary["selected_checkpoint"] = str(selected)
            return result["metrics"]
        finally:
            finish_wandb(self)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train, validate and nominal-test PIC-VAE on DAMADICS.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device")
    parser.add_argument("--run-name")
    parser.add_argument("--wandb-mode", choices=("online", "offline"))
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    path = args.config.resolve()
    raw = load_toml_config(path)
    for section, key, value in (("training", "device", args.device),
                                ("experiment", "name", args.run_name),
                                ("wandb", "mode", args.wandb_mode)):
        if value is not None:
            raw[section][key] = value
    if args.no_wandb:
        raw["wandb"]["enabled"] = False
    for section, key in (("data", "data_dir"), ("data", "split_dir"), ("experiment", "output_dir")):
        raw[section][key] = str((ROOT / raw[section][key]).resolve())
    config = load_experiment_config(path, raw_config=raw)
    experiment = DamadicsExperiment(config, raw)
    experiment.fit()
    print(f"Run complete: {experiment.run_dir}")


if __name__ == "__main__":
    main()
