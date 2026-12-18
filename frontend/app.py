#!/usr/bin/env python3
"""Serve the stateful WR gated causal-state monitor locally.

Training is not performed here. The monitor loads one trained checkpoint and
simulates a telemetry stream with one rolling window per browser request:

    python frontend/app.py

Then open http://127.0.0.1:8765. Validation CRPS calibration can be run from
the UI or once at startup with ``--calibrate``.

The browser and server communicate through six stateful endpoints:

    GET  /api/status     -> checkpoint, files, and frontend defaults
    POST /api/calibrate  -> validation-only CRPS percentile calibration
    POST /api/start      -> create a test session; run no model inference
    POST /api/step       -> initialize or evaluate exactly one rolling window
    POST /api/settings   -> change alpha/rho and anomaly injection
    POST /api/stop       -> release the selected file and latent state

The server never evaluates an entire test file before playback. Model state and
the random generator remain in ``SimulationSession`` between ``/api/step``
requests, making browser pause/resume equivalent to inference pause/resume.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import uuid
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import torch


# Direct execution sets sys.path to frontend/, but project imports live at the
# repository root. Insert it before importing evaluator modules so both
# ``python frontend/app.py`` and ``python -m frontend.app`` work.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.masked_reconstruction_eval import MaskedReconstructionEvaluator  # noqa: E402
from utils.anomaly_persistence import consecutive_persistence  # noqa: E402
from RQ2.common import load_regime_std, stable_seed  # noqa: E402
from frontend.anomalies import InjectionSettings, LiveAnomalyDataset  # noqa: E402


STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_ALPHA_PERCENTILES = (95.0, 99.0)
DEFAULT_CHECKPOINT = REPO_ROOT / "model_weights" / "r30_best_streaming_crps.pt"
DEFAULT_STATS_FILE = REPO_ROOT / "model_weights" / "regime_channel_statistics.json"


def find_calibration_file(checkpoint: Path) -> Path:
    """Keep shared-model calibrations out of the tracked model directory."""

    if checkpoint.resolve() == DEFAULT_CHECKPOINT.resolve():
        return REPO_ROOT / "outputs" / "frontend" / "r30_calibrations.json"

    local_multi = checkpoint.parent / "masked_crps_calibrations.json"
    local_single = checkpoint.parent / "masked_crps_thresholds.json"
    if local_multi.exists():
        return local_multi

    run_name = checkpoint.parent.name
    rq2_root = REPO_ROOT / "outputs" / "RQ2"
    candidates = list(rq2_root.glob(f"**/{run_name}/calibrations.json"))
    if candidates:
        return max(candidates, key=lambda path: path.stat().st_mtime)
    return local_single if local_single.exists() else local_multi


def calibration_sample_count(path: Path) -> int | None:
    """Read the draw count from either a single or multi-alpha JSON file."""

    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(payload.get("window_gate_thresholds"), dict):
        value = payload.get("num_samples")
        return int(value) if value is not None else None
    for calibration in payload.values():
        if isinstance(calibration, dict) and calibration.get("num_samples") is not None:
            return int(calibration["num_samples"])
    return None


def percentile_key(percentile: float) -> str:
    return f"{float(percentile):g}"


def validate_persistence(value: int | float) -> int:
    value = float(value)
    if not math.isfinite(value) or not value.is_integer() or value < 1:
        raise ValueError("Persistence must be a positive whole window count")
    return int(value)


@dataclass
class SimulationSession:
    """State that must survive between real-time browser requests.

    Field roles:

    - ``dataset`` owns one resampled test file and exposes chronological windows.
    - ``next_step`` is the next dataset index that may be evaluated.
    - ``previous_z_selected`` is the gated state from the last window.
    - ``generator`` advances across epsilon draws so repeated steps do not reuse
      identical noise while the whole run remains reproducible.
    - ``window_gate_thresholds`` select factual versus prior state from the
      median normalized CRPS of each newly arrived tail.
    - ``persistence_run_lengths`` counts consecutive gated windows separately
      for each target channel.

    A root or accepted non-root stores its F_psi state. A rejected non-root
    stores the p_lambda mean so suspect measurements do not reach descendants.
    """

    session_id: str
    file_name: str
    dataset: object
    generator: torch.Generator
    next_step: int
    previous_z_selected: torch.Tensor | None
    alpha_percentile: float
    window_gate_thresholds: dict[str, float]
    persistence_required_windows: int
    persistence_run_lengths: list[int]
    injection_run_lengths: list[int]
    last_sample_index: int = -1
    current_score_available: bool = False


class FrontendServer(ThreadingHTTPServer):
    """Own the loaded model, calibration, test files, and live sessions.

    ``ThreadingHTTPServer`` may dispatch simultaneous requests. Model inference
    and random sampling are serialized by ``model_lock``; session dictionary
    replacement/removal is protected by ``session_lock``.
    """

    def __init__(
        self,
        server_address: tuple[str, int],
        evaluator: MaskedReconstructionEvaluator,
        threshold_file: Path,
        num_samples: int,
        crps_percentile: float,
        default_persistence_windows: int,
        batch_size: int,
        stats_file: Path = DEFAULT_STATS_FILE,
    ) -> None:
        super().__init__(server_address, FrontendHandler)
        # Evaluator construction has already loaded the checkpoint. These fields
        # define the evaluation protocol and must match calibration metadata.
        self.evaluator = evaluator
        self.threshold_file = threshold_file
        self.num_samples = int(num_samples)
        self.crps_percentile = float(crps_percentile)
        self.streaming_stride_samples = int(evaluator.transition_stride_samples)
        self.default_persistence_windows = int(default_persistence_windows)
        self.batch_size = int(batch_size)
        self.stats_file = stats_file
        self.regime_std = None
        self.interval_levels = evaluator.config.streaming_evaluation_interval_levels
        # PyTorch modules are read-only in eval mode, but the session generator
        # and next_step are mutable. A single inference lock makes one /api/step
        # an atomic chronological operation.
        self.model_lock = threading.Lock()
        self.session_lock = threading.Lock()
        self.sessions: dict[str, SimulationSession] = {}
        self.calibrations = self._load_existing_calibrations()
        spec_by_name = {spec.name: spec for spec in evaluator.node_specs}
        self.target_node_by_channel = tuple(
            node_name
            for node_name in evaluator.target_node_names
            for _ in spec_by_name[node_name].channels
        )

        test_dir = evaluator.config.data_dir / "test"
        self.test_files = {
            path.name: path.resolve() for path in sorted(test_dir.glob("*.txt"))
        }
        if not self.test_files:
            raise FileNotFoundError(f"No test telemetry files found in {test_dir}")

    def _load_existing_calibrations(self) -> dict[str, dict]:
        """Load compatible single- or multi-alpha validation calibrations."""

        if not self.threshold_file.exists():
            return {}
        try:
            payload = json.loads(self.threshold_file.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError) as exc:
            print(f"Ignoring unreadable CRPS calibration file: {exc}")
            return {}
        if not isinstance(payload, dict):
            print("Ignoring CRPS calibration file because it is not a JSON object")
            return {}

        if isinstance(payload.get("window_gate_thresholds"), dict):
            candidates = {percentile_key(payload.get("percentile", 0.0)): payload}
        else:
            candidates = payload

        compatible = {}
        for calibration in candidates.values():
            if not isinstance(calibration, dict):
                continue
            try:
                percentile = float(calibration["percentile"])
                if not isinstance(calibration.get("window_gate_thresholds"), dict):
                    raise ValueError("missing window_gate_thresholds")
                self.evaluator.validate_calibration(
                    calibration,
                    num_samples=self.num_samples,
                    percentile=percentile,
                )
            except (ValueError, TypeError, KeyError) as exc:
                print(f"Ignoring incompatible CRPS calibration: {exc}")
                continue
            compatible[percentile_key(percentile)] = calibration
        return compatible

    def _save_calibrations(self) -> None:
        """Store UI-created calibrations at the selected threshold path."""

        output_path = self.threshold_file
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(self.calibrations, indent=2) + "\n",
            encoding="utf-8",
        )

    def calibrate(self, percentile: float) -> dict:
        """Fit per-target window-gate thresholds on validation files only.

        Calibration uses clean teacher-forced parents/history for each masked
        node. Alert persistence counts consecutive uses of this same gate.
        """

        percentile = float(percentile)
        if not 0.0 <= percentile <= 100.0:
            raise ValueError("CRPS percentile must be between 0 and 100")
        with self.model_lock:
            calibration = self.evaluator.calibrate_validation_thresholds(
                percentile=percentile,
                num_samples=self.num_samples,
                batch_size=self.batch_size,
                interval_levels=self.interval_levels,
            )
            self.calibrations[percentile_key(percentile)] = calibration
            self._save_calibrations()
            self.crps_percentile = percentile
            # A running test must not retain thresholds from an older
            # calibration after this operation completes.
            with self.session_lock:
                self.sessions.clear()
            return calibration

    def _resolve_calibration(
        self,
        requested_percentile: float | None,
    ) -> dict:
        """Resolve one validation calibration by alpha percentile."""

        if not self.calibrations:
            raise RuntimeError(
                "No compatible validation CRPS thresholds are loaded. "
                "Run validation calibration first."
            )
        percentile = (
            self.crps_percentile
            if requested_percentile is None
            else float(requested_percentile)
        )
        calibration = self.calibrations.get(percentile_key(percentile))
        if calibration is None:
            available = ", ".join(
                f"{float(value) / 100:g}" for value in self.available_percentiles
            )
            raise ValueError(
                f"No calibration is loaded for alpha={percentile / 100:g}. "
                f"Available alpha values: {available or 'none'}"
            )
        self.evaluator.validate_calibration(
            calibration,
            num_samples=self.num_samples,
            percentile=percentile,
        )
        return calibration

    @property
    def available_percentiles(self) -> tuple[float, ...]:
        return tuple(
            sorted(
                float(calibration["percentile"])
                for calibration in self.calibrations.values()
            )
        )

    def start_simulation(
        self,
        file_name: str,
        requested_percentile: float | None,
        persistence_windows: int | float,
        injection: dict | None = None,
    ) -> dict:
        """Create a test session without precomputing any test predictions."""

        if file_name not in self.test_files:
            raise ValueError(f"Unknown test file: {file_name!r}")
        calibration = self._resolve_calibration(requested_percentile)
        alpha_percentile = float(calibration["percentile"])
        window_gate_thresholds = {
            name: float(calibration["window_gate_thresholds"][name])
            for name in self.evaluator.target_channel_names
        }
        persistence_required_windows = validate_persistence(persistence_windows)
        injection_settings = InjectionSettings(self.target_node_by_channel[0]).updated(
            injection, self.target_node_by_channel,
        )
        regime_std = self.injection_scales(injection_settings)

        # Reading and resampling a selected file creates the simulation's input
        # stream. No encoder, flow, or decoder call occurs until /api/step.
        dataset = self.evaluator.make_streaming_dataset(
            self.test_files[file_name],
            self.streaming_stride_samples,
        )
        dataset = LiveAnomalyDataset(
            dataset, self.target_node_by_channel, self.evaluator.target_channel_names,
            injection_settings, regime_std,
            stable_seed(self.evaluator.config.seed, file_name, "live-injection"),
        )
        # Offset each file's generator seed deterministically. Reopening the same
        # file reproduces its draws; different files do not share the same draw
        # sequence merely because both begin at step zero.
        session_id = uuid.uuid4().hex
        file_index = list(self.test_files).index(file_name)
        session = SimulationSession(
            session_id=session_id,
            file_name=file_name,
            dataset=dataset,
            generator=self.evaluator.new_sampling_generator(
                seed_offset=10_000 + file_index,
            ),
            next_step=0,
            previous_z_selected=None,
            alpha_percentile=alpha_percentile,
            window_gate_thresholds=window_gate_thresholds,
            persistence_required_windows=persistence_required_windows,
            persistence_run_lengths=[0] * len(self.evaluator.target_channel_names),
            injection_run_lengths=[0] * len(self.evaluator.target_channel_names),
        )
        with self.session_lock:
            # The frontend is a single-user local monitor. Starting another file
            # releases the previous file and its latent state.
            self.sessions = {session_id: session}

        # This response contains metadata only. The browser allocates one slot
        # per physical file sample from total_file_samples, but no observed or
        # predicted arrays are populated until the first /api/step response.
        return {
            "session_id": session_id,
            "file": file_name,
            "targets": list(self.evaluator.target_channel_names),
            "target_nodes": list(self.target_node_by_channel),
            "total_steps": len(dataset),
            "total_file_samples": int(len(dataset.raw_x)),
            "initialization_end_seconds": dataset.initialization_end_seconds,
            "first_score_seconds": dataset.first_score_seconds,
            "streaming_stride_samples": self.streaming_stride_samples,
            "streaming_stride_seconds": (
                self.streaming_stride_samples / self.evaluator.config.sample_rate_hz
            ),
            "window_samples": self.evaluator.train_dataset.window_samples,
            "window_seconds": self.evaluator.config.window_seconds,
            "num_samples": self.num_samples,
            "alpha": alpha_percentile / 100.0,
            "alpha_percentile": alpha_percentile,
            "window_gate_thresholds": window_gate_thresholds,
            "persistence_required_windows": persistence_required_windows,
            "injection": asdict(injection_settings),
            "interval_levels": [
                int(round(level * 100)) for level in self.interval_levels
            ],
        }

    def injection_scales(self, settings: InjectionSettings):
        if settings.anomaly_type != "off" and self.regime_std is None:
            self.regime_std = load_regime_std(self.stats_file, self.evaluator.channels)
        return self.regime_std

    @staticmethod
    def session_settings(session: SimulationSession) -> dict:
        return {
            "alpha_percentile": session.alpha_percentile,
            "window_gate_thresholds": dict(session.window_gate_thresholds),
            "persistence_required_windows": session.persistence_required_windows,
            "injection": asdict(session.dataset.settings),
        }

    def update_settings(
        self,
        session_id: str,
        requested_percentile: float | None = None,
        persistence_windows: int | float | None = None,
        injection: dict | None = None,
    ) -> dict:
        """Apply settings between steps without rerunning any model inference."""

        with self.model_lock:
            with self.session_lock:
                session = self.sessions.get(session_id)
            if session is None:
                raise ValueError("Simulation session is missing or has expired")

            percentile = (
                session.alpha_percentile
                if requested_percentile is None else float(requested_percentile)
            )
            required = (
                session.persistence_required_windows
                if persistence_windows is None else validate_persistence(persistence_windows)
            )
            calibration = self._resolve_calibration(percentile)
            thresholds = {
                name: float(calibration["window_gate_thresholds"][name])
                for name in self.evaluator.target_channel_names
            }
            injection_settings = session.dataset.settings.updated(
                injection, self.target_node_by_channel,
            )
            regime_std = self.injection_scales(injection_settings)
            injection_changed = injection_settings != session.dataset.settings
            alpha_changed = percentile != session.alpha_percentile
            rho_changed = required != session.persistence_required_windows
            session.alpha_percentile = percentile
            session.window_gate_thresholds = thresholds
            session.persistence_required_windows = required
            session.dataset.configure(injection_settings, regime_std)
            if alpha_changed:
                # A persistent run must use one threshold throughout. Keep the
                # selected latent state and RNG; the new gate acts next window.
                session.persistence_run_lengths = [0] * len(thresholds)
                session.current_score_available = False

            return {
                "session_id": session_id,
                **self.session_settings(session),
                "alpha_changed": alpha_changed,
                "rho_changed": rho_changed,
                "injection_changed": injection_changed,
                "change_sample": session.last_sample_index + 0.5,
                "next_step": session.next_step,
                "current_window_persistent_anomaly": (
                    [count >= required for count in session.persistence_run_lengths]
                    if rho_changed and session.current_score_available else None
                ),
                "current_window_eligible_anomaly": (
                    [count >= required for count in session.injection_run_lengths]
                    if rho_changed and session.current_score_available else None
                ),
            }

    def step_simulation(self, session_id: str) -> dict:
        """Run one chronological model call and advance one rolling window."""

        # The model and session generator are stateful. Holding this lock keeps
        # rapid browser requests from evaluating the same window twice or
        # interleaving random draws.
        with self.model_lock:
            with self.session_lock:
                session = self.sessions.get(session_id)
            if session is None:
                raise ValueError("Simulation session is missing or has expired")
            if session.next_step >= len(session.dataset):
                return {
                    "session_id": session_id,
                    "done": True,
                    "step_index": session.next_step,
                    "total_steps": len(session.dataset),
                }

            if session.next_step == 0:
                # Window zero establishes observed state. It is displayed, but
                # there is no transition and therefore no masked CRPS yet.
                result = self.evaluator.initialize_streaming_step(session.dataset)
                session.previous_z_selected = result.pop("selected_z").detach()
                session.next_step = 1
                session.last_sample_index = int(result["sample_indices"][-1])
                result.update(
                    {
                        "session_id": session_id,
                        **self.session_settings(session),
                        "done": session.next_step >= len(session.dataset),
                        "new_tail_start_offset": None,
                        "new_tail_gate_anomaly": [],
                        "new_tail_persistent_anomaly": [],
                        "new_tail_persistence_run_length": [],
                        "window_gate_anomaly": [],
                        "window_persistent_anomaly": [],
                        "window_persistence_run_length": [],
                        "clean_observed": session.dataset.clean_observed(result["sample_indices"]),
                    }
                )
                return result

            if session.previous_z_selected is None:
                raise RuntimeError("Streaming state was not initialized")
            # For k>0, evaluate exactly one transition:
            #
            #   previous selected z -> gated current nodes in topological order
            #
            # Persistence remains display-only. The state gate acts immediately;
            # its per-window decision then advances the alert counter once.
            session.dataset.prepare(session.next_step)
            result = self.evaluator.predict_streaming_step(
                dataset=session.dataset,
                step_index=session.next_step,
                previous_z_selected=session.previous_z_selected,
                window_gate_thresholds=session.window_gate_thresholds,
                num_samples=self.num_samples,
                interval_levels=self.interval_levels,
                generator=session.generator,
            )
            session.previous_z_selected = result.pop("selected_z").detach()

            # Count the gate decision once per target node/window. A multi-channel
            # node shares one gate flag across all of its channels.
            tail_start = int(result["new_tail_start_offset"])
            window_flags = np.asarray(
                [
                    [
                        bool(result["gated_node_flags"][node_name])
                        for node_name in self.target_node_by_channel
                    ]
                ],
                dtype=bool,
            )
            persistent_window, window_run_lengths, final_run_lengths = (
                consecutive_persistence(
                    window_flags,
                    required_steps=session.persistence_required_windows,
                    initial_run_lengths=np.asarray(
                        session.persistence_run_lengths,
                        dtype=np.int64,
                    ),
                )
            )
            session.persistence_run_lengths = final_run_lengths.tolist()
            # Match RQ2: only effectively changed windows advance ground truth.
            # Alpha affects detector evidence, never the actual injection streak.
            injected = session.dataset.injected
            eligible, _, injection_counts = consecutive_persistence(
                np.asarray([injected], dtype=bool),
                required_steps=session.persistence_required_windows,
                initial_run_lengths=np.asarray(session.injection_run_lengths, dtype=np.int64),
            )
            session.injection_run_lengths = injection_counts.tolist()
            tail_length = len(result["crps"]) - tail_start
            gate_flags = np.repeat(window_flags, tail_length, axis=0)
            persistent_flags = np.repeat(
                persistent_window,
                tail_length,
                axis=0,
            )
            run_lengths = np.repeat(
                window_run_lengths,
                tail_length,
                axis=0,
            )

            session.next_step += 1
            session.last_sample_index = int(result["sample_indices"][-1])
            session.current_score_available = True
            result.update(
                {
                    "session_id": session_id,
                    **self.session_settings(session),
                    "new_tail_gate_anomaly": gate_flags.tolist(),
                    "new_tail_persistent_anomaly": persistent_flags.tolist(),
                    "new_tail_persistence_run_length": run_lengths.tolist(),
                    "window_gate_anomaly": window_flags[0].tolist(),
                    "window_persistent_anomaly": persistent_window[0].tolist(),
                    "window_persistence_run_length": window_run_lengths[0].tolist(),
                    "window_injected": list(injected),
                    "window_injection_attempted": list(session.dataset.attempted),
                    "window_eligible_anomaly": eligible[0].tolist(),
                    "window_injection_run_length": list(session.injection_run_lengths),
                    "clean_observed": session.dataset.clean_observed(result["sample_indices"]),
                    "done": session.next_step >= len(session.dataset),
                }
            )
            return result

    def stop_simulation(self, session_id: str) -> dict:
        """Release one session and its in-memory telemetry file."""

        with self.session_lock:
            removed = self.sessions.pop(session_id, None)
        return {"stopped": removed is not None}

    def status_payload(self) -> dict:
        """Return model and default UI settings without loading a test file."""

        available = self.available_percentiles
        selected_percentile = (
            self.crps_percentile
            if self.crps_percentile in available or not available
            else available[0]
        )
        selected = self.calibrations.get(percentile_key(selected_percentile))
        alpha_options = sorted(set(DEFAULT_ALPHA_PERCENTILES) | set(available))
        return {
            "files": list(self.test_files),
            "targets": list(self.evaluator.target_channel_names),
            "target_nodes": list(self.target_node_by_channel),
            "checkpoint": str(self.evaluator.checkpoint_path.resolve()),
            "config": str(self.evaluator.config_path.resolve()),
            "threshold_file": str(self.threshold_file.resolve()),
            "calibrated": bool(self.calibrations),
            "available_alpha_percentiles": list(available),
            "available_alphas": [value / 100.0 for value in available],
            "alpha_percentile_options": alpha_options,
            "window_gate_thresholds_by_alpha": {
                key: calibration["window_gate_thresholds"]
                for key, calibration in self.calibrations.items()
            },
            "window_gate_thresholds": (
                None
                if selected is None
                else selected["window_gate_thresholds"]
            ),
            "crps_percentile": selected_percentile,
            "alpha": selected_percentile / 100.0,
            "num_samples": self.num_samples,
            "streaming_stride_samples": self.streaming_stride_samples,
            "streaming_stride_seconds": (
                self.streaming_stride_samples / self.evaluator.config.sample_rate_hz
            ),
            "default_persistence_windows": self.default_persistence_windows,
            "rho_options": [1, 2, 5, 10],
            "injection": asdict(InjectionSettings(self.target_node_by_channel[0])),
            "sample_rate_hz": self.evaluator.config.sample_rate_hz,
            "window_samples": self.evaluator.train_dataset.window_samples,
            "window_seconds": self.evaluator.config.window_seconds,
            "training_window_stride_seconds": self.evaluator.config.stride_seconds,
            "streaming_test_inference": True,
        }


class FrontendHandler(BaseHTTPRequestHandler):
    """Translate HTTP requests into ``FrontendServer`` method calls.

    The handler contains no model logic. It parses/validates JSON structure,
    delegates to the shared server object, and serializes results. Exceptions are
    returned as JSON so the browser can display useful messages instead of an
    opaque failed request.
    """

    server: FrontendServer
    server_version = "WRMaskedReconstruction/0.3"

    def do_GET(self) -> None:
        """Return status JSON or one of the three static frontend files."""

        path = urlparse(self.path).path
        if path == "/api/status":
            self._send_json(self.server.status_payload())
            return

        static_files = {
            "/": ("index.html", "text/html; charset=utf-8"),
            "/app.js": ("app.js", "text/javascript; charset=utf-8"),
            "/styles.css": ("styles.css", "text/css; charset=utf-8"),
        }
        item = static_files.get(path)
        if item is None:
            self.send_error(404)
            return
        file_name, content_type = item
        raw = (STATIC_DIR / file_name).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self) -> None:
        """Dispatch calibration and stateful simulation commands."""

        path = urlparse(self.path).path
        try:
            body = self._read_json()
            if path == "/api/calibrate":
                percentile = float(body.get("percentile", self.server.crps_percentile))
                self._send_json(self.server.calibrate(percentile))
                return
            if path == "/api/start":
                self._send_json(
                    self.server.start_simulation(
                        file_name=str(body.get("file", "")),
                        requested_percentile=(
                            None
                            if body.get("percentile") in (None, "")
                            else float(body["percentile"])
                        ),
                        persistence_windows=body.get(
                            "persistence_windows",
                            self.server.default_persistence_windows,
                        ),
                        injection=body.get("injection"),
                    )
                )
                return
            if path == "/api/step":
                self._send_json(
                    self.server.step_simulation(str(body.get("session_id", "")))
                )
                return
            if path == "/api/settings":
                self._send_json(
                    self.server.update_settings(
                        session_id=str(body.get("session_id", "")),
                        requested_percentile=body.get("percentile"),
                        persistence_windows=body.get("persistence_windows"),
                        injection=body.get("injection"),
                    )
                )
                return
            if path == "/api/stop":
                self._send_json(
                    self.server.stop_simulation(str(body.get("session_id", "")))
                )
                return
            self.send_error(404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    def _read_json(self) -> dict:
        """Read one optional JSON object from the request body."""

        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Request JSON must be an object")
        return payload

    def _send_json(self, payload: object, status: int = 200) -> None:
        """Serialize a finite JSON response with an explicit content length."""

        raw = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, format: str, *args: object) -> None:
        print(f"frontend: {format % args}")


def parse_args() -> argparse.Namespace:
    """Define server, checkpoint, sampling, and streaming CLI options."""

    parser = argparse.ArgumentParser(
        description="Local stateful WR gated causal-state CRPS frontend."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Optional matching TOML; defaults to the checkpoint's recorded TOML."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Trained checkpoint; defaults to model_weights/r30_best_streaming_crps.pt.",
    )
    parser.add_argument(
        "--threshold-file",
        type=Path,
        default=None,
        help=(
            "Single- or multi-alpha validation calibration JSON; for the "
            "shared model, defaults to outputs/frontend/r30_calibrations.json."
        ),
    )
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument(
        "--stats-file", type=Path, default=DEFAULT_STATS_FILE,
        help="Validation regime statistics used for RQ2 anomaly magnitudes.",
    )
    parser.add_argument(
        "--alpha",
        "--crps-percentile",
        dest="alpha_percentile",
        type=float,
        default=None,
        help="Default validation percentile, such as 95 or 99.",
    )
    parser.add_argument(
        "--rho",
        "--persistence-windows",
        dest="persistence_windows",
        type=int,
        default=5,
        help="Default persistence in consecutive windows.",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--device",
        default=None,
        help="Inference device override, for example cuda:0 or cpu.",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Calibrate validation thresholds before starting the server.",
    )
    return parser.parse_args()


def main() -> None:
    """Load one evaluator, validate time units, and run the local HTTP server."""

    args = parse_args()
    checkpoint = (args.checkpoint or DEFAULT_CHECKPOINT).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}. Pass --checkpoint to use another model."
        )
    threshold_file = (
        args.threshold_file.resolve()
        if args.threshold_file
        else find_calibration_file(checkpoint).resolve()
    )

    evaluator = MaskedReconstructionEvaluator(
        config_path=args.config,
        checkpoint_path=checkpoint,
        device=args.device,
    )
    crps_percentile = (
        evaluator.config.streaming_evaluation_threshold_percentile
        if args.alpha_percentile is None
        else float(args.alpha_percentile)
    )
    saved_num_samples = calibration_sample_count(threshold_file)
    num_samples = (
        (
            saved_num_samples
            if saved_num_samples is not None
            else evaluator.config.streaming_evaluation_num_samples
        )
        if args.num_samples is None
        else int(args.num_samples)
    )
    batch_size = (
        evaluator.config.streaming_evaluation_batch_size
        if args.batch_size is None
        else int(args.batch_size)
    )
    streaming_stride_samples = evaluator.transition_stride_samples
    streaming_stride_seconds = evaluator.transition_stride_seconds

    server = FrontendServer(
        server_address=(args.host, args.port),
        evaluator=evaluator,
        threshold_file=threshold_file,
        num_samples=num_samples,
        crps_percentile=crps_percentile,
        default_persistence_windows=args.persistence_windows,
        batch_size=batch_size,
        stats_file=args.stats_file,
    )
    if args.calibrate:
        print("Calibrating CRPS thresholds on validation files...")
        calibration = server.calibrate(crps_percentile)
        print(
            "Validation window gate thresholds: "
            f"{calibration['window_gate_thresholds']}"
        )

    print(f"Serving masked reconstruction monitor at http://{args.host}:{args.port}")
    print(f"Checkpoint: {checkpoint}")
    print(f"Config: {config}")
    print(f"Threshold file: {threshold_file.resolve()}")
    print(
        "Available alpha values: "
        + (
            ", ".join(f"{value / 100:g}" for value in server.available_percentiles)
            or "none (calibrate from the browser)"
        )
    )
    print(
        "Streaming update: "
        f"{streaming_stride_samples} samples = {streaming_stride_seconds:g} seconds"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
