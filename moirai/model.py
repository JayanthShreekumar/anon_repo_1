"""One shared Moirai with graph-restricted conditional tasks and optional gating."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from moirai import ROOT
from moirai.config import Config, check_checkout
import uni2ts
from uni2ts.loss.packed import PackedNLLLoss
from uni2ts.model.moirai import MoiraiForecast, MoiraiModule
from utils.masked_reconstruction_eval import (
    PREDICTIVE_SCALE_FLOOR_FRACTION, scale_normalized_crps, new_tail_median_score,
)

assert Path(uni2ts.__file__).resolve().is_relative_to(ROOT / "uni2ts"), "Imported a different Uni2TS checkout"


class GraphMoirai(nn.Module):
    """Select graph-permitted inputs for one shared pretrained Moirai module.

    The graph restricts measurement access; it does not add structural equations
    or physical node-name embeddings to Moirai. Window history is supplied by the
    caller rather than retained as a recurrent latent state inside this wrapper.
    """

    def __init__(self, module, config: Config, mean, std):
        super().__init__()
        graph = config.graph
        order = graph.topological_order()
        self.channels = graph.channel_order()
        # Parent decisions must precede child predictions within a gated window.
        self.targets = [name for name in order if name in graph.masked_reconstruction_nodes]
        assert self.targets, "Configure at least one monitored target"
        assert all(graph.nodes[name].is_observed for name in self.targets)
        assert config.patch_size in module.patch_sizes, (
            f"Patch size {config.patch_size} is unsupported by the pretrained model; "
            f"set --patch-size explicitly to one of {module.patch_sizes}"
        )
        self.patch_size = config.patch_size
        self.normalize = config.normalize
        # Train-only statistics follow the complete graph channel order. Keep
        # them on the model's device for inverse normalization during scoring.
        self.register_buffer("channel_mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("channel_std", torch.as_tensor(std, dtype=torch.float32))
        assert self.channel_mean.shape == self.channel_std.shape == (len(self.channels),)
        assert torch.isfinite(self.channel_mean).all() and torch.isfinite(self.channel_std).all()
        assert (self.channel_std > 0).all()
        # This wrapper always owns the same module. Task-specific dimensions
        # change temporarily in native_batch; no per-target models are created.
        # A fixed patch size also avoids auto-selection requesting extra history.
        self.forecast = MoiraiForecast(
            module=module, context_length=config.window_samples, prediction_length=config.window_samples,
            target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0,
            patch_size=config.patch_size, num_samples=config.num_samples,
        )
        self.loss_function = PackedNLLLoss()
        parents = graph.parents()

        def measured_inputs(name):
            # Bypass M with its measured inputs I/F. Recurse only through
            # unmeasured nodes, stopping at observed sensors; do not add all
            # observed ancestors or attempt to reconstruct M's latent history.
            for parent in parents[name]:
                if graph.nodes[parent].is_observed:
                    yield parent
                else:
                    yield from measured_inputs(parent)

        self.context_nodes = {name: list(dict.fromkeys(measured_inputs(name))) for name in self.targets}
        index = {channel: i for i, channel in enumerate(self.channels)}
        self.target_indices = {name: [index[c] for c in graph.nodes[name].channels] for name in self.targets}
        self.context_indices = {
            name: [index[c] for parent in self.context_nodes[name] for c in graph.nodes[parent].channels]
            for name in self.targets
        }
        # Predictions and thresholds use this target-channel order, which is
        # distinct from the complete measurement order used for input context.
        self.output_indices = [i for name in self.targets for i in self.target_indices[name]]
        self.target_channels = [self.channels[i] for i in self.output_indices]

    @property
    def module(self):
        return self.forecast.module

    @property
    def device(self):
        return self.channel_mean.device

    def native_batch(self, history, current, target, supervision=False):
        """Convert [batch, all_channels, time] windows into one conditional task.

        History contains the preceding target/context windows; current supplies
        only permitted parent covariates. The current target is present solely
        as a masked training label when supervision=True.
        """

        assert history.shape == current.shape
        assert history.ndim == 3 and history.shape[1:] == (len(self.channels), self.forecast.hparams.context_length)
        assert torch.isfinite(history).all() and torch.isfinite(current).all()
        target_indices = self.target_indices[target]
        context_indices = self.context_indices[target]
        past = history[:, target_indices].transpose(1, 2)
        # Uni2TS calls these "future" covariates, but they are already measured
        # in the current sensor-validation window. Unrelated channels and
        # descendants never enter this task's tensors.
        features = torch.cat((history[:, context_indices], current[:, context_indices]), dim=-1).transpose(1, 2)
        # _convert is a private API, so the checkout is pinned and validated.
        # It aligns/pads patches and assigns prediction_mask only to the target's
        # current patches. Native Moirai excludes those patches from its scaler
        # and replaces their input embeddings, even when labels are supplied.
        with self.forecast.hparams_context(target_dim=len(target_indices), feat_dynamic_real_dim=len(context_indices)):
            values = self.forecast._convert(
                self.patch_size, past_target=past,
                past_observed_target=torch.ones_like(past, dtype=torch.bool),
                past_is_pad=torch.zeros(past.shape[:2], dtype=torch.long, device=past.device),
                future_target=current[:, target_indices].transpose(1, 2) if supervision else None,
                feat_dynamic_real=features if context_indices else None,
                observed_feat_dynamic_real=torch.ones_like(features, dtype=torch.bool) if context_indices else None,
            )
        batch = dict(zip(("target", "observed_mask", "sample_id", "time_id", "variate_id", "prediction_mask"), values))
        batch["patch_size"] = torch.full_like(batch["time_id"], self.patch_size)
        assert batch["time_id"].max() < self.module.max_seq_len, "Context exceeds pretrained position support"
        return batch

    def loss(self, history, current, target):
        """Supervise only current target values with Moirai's native likelihood."""

        batch = self.native_batch(history, current, target, supervision=True)
        distribution = self.module(**batch)
        # prediction_mask selects target patches; observed_mask excludes padding.
        # Context channels influence the prediction but receive no local loss.
        loss = self.loss_function(pred=distribution, **{key: batch[key] for key in (
            "target", "prediction_mask", "observed_mask", "sample_id", "variate_id",
        )})
        assert torch.isfinite(loss), f"Nonfinite training loss for {target}"
        return loss

    def format_samples(self, samples, target):
        """Extract target predictions as [samples, batch, channels, time]."""

        dimensions = len(self.target_indices[target])
        # Native distributions also contain history/context tokens and padded
        # patch positions; _format_preds removes them before metrics/selection.
        formatted = self.forecast._format_preds(self.patch_size, samples, dimensions)
        if dimensions == 1:
            formatted = formatted.unsqueeze(-1)
        return formatted.permute(1, 0, 3, 2)  # [samples, batch, channels, time]

    @torch.no_grad()
    def transition(self, history, current, num_samples, thresholds=None, gate=False):
        """Predict one window in graph order and select its next trusted context.

        selected stays in input units (train-standardized when normalize=True).
        Metrics are in physical units. Original measurements remain available
        for scoring even when a replacement is selected for propagation.
        """

        assert num_samples >= 2
        assert not gate or thresholds is not None, "Calibrate thresholds before enabling the gate"
        if thresholds is not None:
            assert thresholds.shape == (len(self.output_indices),) and torch.isfinite(thresholds).all()
        # Unmonitored sensors, including trusted roots, retain their measurements.
        # This internal copy can change without altering the observations/files.
        selected = current.clone()
        results = {key: [] for key in (
            "mean", "median", "lower50", "upper50", "lower90", "upper90",
            "crps", "normalized_crps", "scores", "raw_flags", "gate_applied",
        )}
        offset = 0
        for target in self.targets:
            indices = self.target_indices[target]
            # Read current parent context from selected: earlier rejected parents
            # have already been replaced before their children reach this loop.
            distribution = self.module(**self.native_batch(history, selected, target))
            samples = self.format_samples(distribution.sample((num_samples,)), target)
            # The analytic mean is a value at each time position, not a temporal
            # average or one sampled trajectory. Samples estimate CRPS/intervals;
            # their median is the reported point forecast for PIC-VAE-style RMSE.
            mean = self.format_samples(distribution.mean.unsqueeze(0), target)[0]
            assert torch.isfinite(samples).all() and torch.isfinite(mean).all(), f"Nonfinite prediction for {target}"
            observed = current[:, indices]
            scale = self.channel_std[indices][None, :, None]
            shift = self.channel_mean[indices][None, :, None]
            # Native Moirai restores predictions to its input units. Undo the
            # external train normalization once for physical-unit metrics; its
            # own per-variable window scaling remains part of the native model.
            physical_samples = samples * scale + shift if self.normalize else samples
            physical_observed = observed * scale + shift if self.normalize else observed
            intervals = torch.quantile(physical_samples, samples.new_tensor([0.5, 0.25, 0.75, 0.05, 0.95]), dim=0)
            # Match PIC-VAE exactly: normalize each time point by MC population
            # spread, with train_std clamped before multiplying the floor fraction.
            crps, normalized = scale_normalized_crps(
                physical_samples, physical_observed,
                scale.abs().clamp_min(torch.finfo(samples.dtype).eps) * PREDICTIVE_SCALE_FLOOR_FRACTION,
            )
            # Non-overlapping windows consist entirely of newly arrived samples.
            # This is median(CRPS_t / predictive_std_t), not a ratio of medians.
            scores = new_tail_median_score(normalized, current.shape[-1])
            flags = torch.zeros_like(scores, dtype=torch.bool) if thresholds is None else scores >= thresholds[offset:offset + len(indices)]
            reject = flags.any(dim=1, keepdim=True) & gate
            # Any flagged channel replaces the node's entire multichannel window.
            # Selection is immediate and independent of alert persistence.
            # Only a mean trajectory is propagated; upstream uncertainty is not
            # marginalized in the subsequent child predictions.
            selected[:, indices] = torch.where(reject.unsqueeze(-1), mean, observed)
            for key, value in {
                "mean": mean * scale + shift if self.normalize else mean,
                **dict(zip(("median", "lower50", "upper50", "lower90", "upper90"), intervals)),
                "crps": crps, "normalized_crps": normalized, "scores": scores,
                "raw_flags": flags, "gate_applied": reject.expand_as(flags),
            }.items():
                results[key].append(value)
            offset += len(indices)
        return {"selected": selected, **{key: torch.cat(values, dim=1) for key, values in results.items()}}


def load_checkpoint(path: str | Path, device: str):
    """Restore native weights plus the saved graph, geometry, and train statistics."""

    check_checkout()
    path = Path(path).resolve()
    saved = json.loads((path / "run.json").read_text())
    assert saved["format_version"] == 1
    from moirai import UNI2TS_REVISION
    assert saved["uni2ts_revision"] == UNI2TS_REVISION
    # Rebuild from recorded contents, not the current external TOML or data.
    # Channel/context checks catch changes in adapter ordering or graph mapping.
    config = Config(**saved["config"])
    model = GraphMoirai(MoiraiModule.from_pretrained(str(path)), config, saved["mean"], saved["std"]).to(device).eval()
    assert model.channels == saved["channels"] and model.targets == saved["targets"]
    assert model.context_nodes == saved["contexts"], "Graph context differs from training"
    return model, config
