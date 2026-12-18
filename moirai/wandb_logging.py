"""Online logging shared by fine-tuning and standalone checkpoint evaluation."""

from contextlib import contextmanager
from dataclasses import asdict
import os

from moirai import UNI2TS_REVISION


@contextmanager
def online_run(config, directory, identity=None):
    """Create a training run or require its recorded identity when evaluating.

    W&B errors propagate. Logging is disabled only by an explicit configuration
    setting; a failed connection never silently changes the run to offline mode.
    """

    if not config.wandb_enabled:
        yield None
        return

    import wandb

    # W&B caches and uploads stay with the local experiment artifacts.
    for key, name in (
        ("WANDB_CACHE_DIR", "cache"), ("WANDB_CONFIG_DIR", "config"),
        ("WANDB_DATA_DIR", "data"), ("WANDB_ARTIFACT_DIR", "artifacts"),
    ):
        path = directory / "wandb_local" / name
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    kwargs = dict(
        project=config.wandb_project, entity=config.wandb_entity or None,
        mode="online", dir=str(directory), tags=list(config.wandb_tags),
        config={**asdict(config), "window_samples": config.window_samples, "uni2ts_revision": UNI2TS_REVISION},
    )
    if identity is None:
        kwargs.update(name=directory.name, resume="never")
    else:
        # A missing/mismatched online run must fail instead of creating a second
        # entry whose test scores are disconnected from the trained model.
        assert identity["project"] == config.wandb_project, "W&B project differs from checkpoint"
        assert not config.wandb_entity or identity["entity"] == config.wandb_entity, "W&B entity differs from checkpoint"
        kwargs.update(entity=identity["entity"], id=identity["id"], resume="must")
    with wandb.init(**kwargs) as run:
        yield run


def log_evaluation(config, checkpoint, results, evaluation_dir):
    """Attach metrics and full-file test plots to the checkpoint's training run."""

    if not config.wandb_enabled:
        return
    import json

    saved = json.loads((checkpoint / "run.json").read_text())
    assert saved["wandb"] is not None, "Checkpoint has no online training run"
    # Gate modes use distinct keys so evaluating both preserves both results.
    prefix = f"{results['split']}/gate_{'on' if results['gate'] else 'off'}"
    metrics = {f"{prefix}/standardized_crps": results["standardized_crps"]}
    for channel, values in results["metrics"].items():
        metrics.update({f"{prefix}/{channel}/{name}": value for name, value in values.items()})
    with online_run(config, checkpoint.parent, saved["wandb"]) as run:
        plots = {}
        if results["split"] == "test":
            from pathlib import Path
            import numpy as np
            import wandb
            from moirai.plot_rq1 import reconstruction_figure
            from matplotlib import pyplot as plt

            graph = config.graph
            tables = {
                node: wandb.Table(columns=["file", "channel", "scored_samples", "reconstruction_plot"])
                for node in graph.masked_reconstruction_nodes
            }
            nodes = {channel: node for node, spec in graph.nodes.items() for channel in spec.channels}
            for file in results["files"]:
                run_id = Path(file["file"]).stem
                with np.load(evaluation_dir / f"{run_id}.npz", allow_pickle=False) as trace:
                    for index, channel in enumerate(results["channels"]):
                        node = nodes[channel]
                        figure = reconstruction_figure(trace, index, channel, node, run_id)
                        try:
                            tables[node].add_data(file["file"], channel, file["samples"], wandb.Image(figure))
                        finally:
                            plt.close(figure)
            mode = "gate_on" if results["gate"] else "gate_off"
            plots = {f"01_streaming/test_{node}_{mode}_reconstruction_files": table for node, table in tables.items()}
        run.log({**metrics, **plots})
        run.summary.update({
            **metrics, f"{prefix}/checkpoint_sha256": results["checkpoint_sha256"],
            f"{prefix}/persistence_windows": results["persistence_windows"],
            f"{prefix}/files": len(results["files"]),
        })
