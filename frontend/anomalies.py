"""Inject the RQ2 perturbations into newly arriving telemetry samples."""

from dataclasses import asdict, dataclass, replace

import numpy as np

from RQ2.common import ANOMALY_TYPES, corrupt_window, stable_seed


@dataclass(frozen=True)
class InjectionSettings:
    node: str
    anomaly_type: str = "off"
    probability: float = 0.2
    mode: str = "windows"
    duration: int = 5

    def updated(self, payload: dict | None, nodes: tuple[str, ...]):
        if payload is None:
            return self
        if not isinstance(payload, dict) or set(payload) - set(asdict(self)):
            raise ValueError("Invalid injection settings")
        settings = replace(self, **payload)
        if settings.node not in nodes:
            raise ValueError("Choose a monitored node for injection")
        if settings.anomaly_type not in ("off", *ANOMALY_TYPES):
            raise ValueError("Unknown anomaly type")
        if settings.mode not in ("windows", "episodes"):
            raise ValueError("Injection mode must be windows or episodes")
        probability = float(settings.probability)
        duration = float(settings.duration)
        if not np.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Injection probability must be between 0 and 1")
        if not np.isfinite(duration) or not duration.is_integer() or duration < 1:
            raise ValueError("Episode duration must be a positive whole window count")
        return replace(settings, probability=probability, duration=int(duration))


class LiveAnomalyDataset:
    """Keep past samples fixed; corrupt each new tail once, before inference.

    Only the current window is cached. Repeated reads (including inference
    retries) return the same corruption. The underlying file stays untouched.
    """

    def __init__(self, base, target_nodes, target_channels, settings, regime_std, seed):
        self.base = base
        self.target_nodes = tuple(target_nodes)
        self.target_indices = [base.channels.index(name) for name in target_channels]
        self.settings = settings
        self.regime_std = regime_std
        # Noise draws must not alter the random injection schedule or model draws.
        self.schedule_rng = np.random.default_rng(stable_seed(seed, "schedule"))
        self.noise_rng = np.random.default_rng(stable_seed(seed, "noise"))
        self.episode_remaining = 0
        self.episode_regime = 0
        self.index = 0
        self.item = base[0]
        self.injected = [False] * len(target_channels)
        self.attempted = [False] * len(target_channels)

    def __len__(self):
        return len(self.base)

    def __getattr__(self, name):
        return getattr(self.base, name)

    def __getitem__(self, index):
        if index != self.index:
            raise ValueError("Prepare the next live window before reading it")
        return self.item

    def configure(self, settings, regime_std):
        if settings != self.settings:
            self.episode_remaining = 0
        self.settings = settings
        self.regime_std = regime_std

    def prepare(self, index):
        if index == self.index:
            return
        if index != self.index + 1:
            raise ValueError("Live injection windows must be processed chronologically")
        item = dict(self.base[index])
        x = item["x"].clone()
        stride = self.base.streaming_stride_samples
        overlap = self.base.window_samples - stride
        if overlap:
            x[:, :overlap] = self.item["x"][:, stride:]
        tail = x[:, overlap:]
        settings = self.settings
        active = False
        regime = int(item["regime"])
        if settings.anomaly_type != "off":
            if settings.mode == "windows":
                active = self.schedule_rng.random() < settings.probability
            else:
                if self.episode_remaining == 0 and self.schedule_rng.random() < settings.probability:
                    self.episode_remaining = settings.duration
                    self.episode_regime = regime
                active = self.episode_remaining > 0
                regime = self.episode_regime
                if active:
                    self.episode_remaining -= 1

        changed = False
        if active:
            for node, channel in zip(self.target_nodes, self.target_indices):
                if node == settings.node:
                    original = tail[channel].clone()
                    channel_changed = corrupt_window(
                        tail, channel_index=channel, regime_id=regime,
                        anomaly_type=settings.anomaly_type, regime_std=self.regime_std,
                        normalization_mean=self.base.mean, normalization_std=self.base.std,
                        normalized=self.base.normalize, rng=self.noise_rng,
                    )
                    if not channel_changed:
                        tail[channel] = original
                    changed |= channel_changed
        self.injected = [changed and node == settings.node for node in self.target_nodes]
        self.attempted = [bool(active) and node == settings.node for node in self.target_nodes]
        item["x"] = x
        self.index, self.item = index, item

    def clean_observed(self, sample_indices):
        return self.base.raw_x[np.ix_(sample_indices, self.target_indices)].tolist()
