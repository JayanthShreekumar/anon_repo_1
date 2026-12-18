"""Fine-tune one pretrained Moirai on graph-restricted nominal prediction tasks."""

from __future__ import annotations

import argparse
import csv
import logging
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from moirai import ROOT, UNI2TS_REVISION
from moirai.config import check_checkout, config_from_args, output_path, save_checkpoint, write_json
from moirai.data import streaming_datasets, training_dataset
from moirai.evaluate import validation_standardized_crps
from moirai.model import GraphMoirai, MoiraiModule
from moirai.wandb_logging import online_run


def train_epoch(model, loader, optimizer, config):
    """Fine-tune shared weights on independent nominal conditional tasks."""

    model.train()
    total, count = 0.0, 0
    for batch in loader:
        windows = batch["x"].to(model.device)
        # Pair windows inside each chunk before flattening [batch, chunk_time].
        # Flattening first would accidentally join histories from different runs.
        history = windows[:, :-1].flatten(0, 1)
        current = windows[:, 1:].flatten(0, 1)
        optimizer.zero_grad(set_to_none=True)
        batch_loss = 0.0
        # All targets see measured nominal parents/history, with no train-time
        # gating. Accumulate equally weighted gradients into the same module,
        # backpropagating each task immediately to avoid retaining all its graphs.
        for target in model.targets:
            loss = model.loss(history, current, target) / len(model.targets)
            loss.backward()
            batch_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm, error_if_nonfinite=True)
        # One optimizer update combines all target tasks; this is not a separate
        # optimizer/model per sensor or a sequential rollout through predictions.
        optimizer.step()
        total += batch_loss * len(history)
        count += len(history)
    assert count > 0
    return total / count


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", "--graph", dest="config", type=Path, default=ROOT / "moirai.toml", help="Dedicated Moirai TOML; CLI settings override its values")
    parser.add_argument("--pretrained", help="Moirai 1.x model ID or local pretrained directory")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--boundaries-csv", type=Path)
    parser.add_argument("--sample-rate-hz", type=float)
    parser.add_argument("--window-seconds", type=float)
    parser.add_argument("--stride-seconds", type=float)
    parser.add_argument("--chunk-length", type=int, help="Training windows per chunk")
    parser.add_argument("--regular-chunk-stride", type=int, help="Stride in windows between regular training chunks")
    parser.add_argument("--transition-chunk-stride", type=int, help="Stride in windows between transition training chunks")
    # None means no CLI override: defaults live in the dedicated Moirai TOML.
    parser.add_argument("--patch-size", type=int, help="Samples per patch; defaults to the number of samples in one window")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--grad-clip-norm", type=float)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--threshold-percentile", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--wandb", dest="wandb_enabled", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    check_checkout()
    config = config_from_args(args)
    torch.manual_seed(config.seed)
    # Estimate normalization on train once; reuse it for all validation files.
    dataset = training_dataset(config)
    validation = streaming_datasets(config, dataset.mean, dataset.std, "val")
    module = MoiraiModule.from_pretrained(config.pretrained, cache_dir=str(ROOT / ".cache" / "huggingface" / "hub"))
    model = GraphMoirai(module, config, dataset.mean, dataset.std).to(config.device)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    directory = output_path(args.output_dir or f"outputs/moirai/graph_{config.sample_rate_hz:g}hz_{config.window_seconds:g}s_{timestamp}")
    # A fresh directory prevents an implicit resume or overwriting another run.
    directory.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True, handlers=[
        logging.StreamHandler(), logging.FileHandler(directory / "train.log"),
    ])
    write_json(directory / "config.json", {"config": asdict(config), "uni2ts_revision": UNI2TS_REVISION, "contexts": model.context_nodes})
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, generator=torch.Generator().manual_seed(config.seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    logging.info("Sampling: %g Hz; samples/window: %s; stride: %gs", config.sample_rate_hz, config.window_samples, config.stride_seconds)
    logging.info("Shared targets in graph order: %s; current contexts: %s", model.targets, model.context_nodes)
    logging.info("Training chunks: %s; output: %s", len(dataset), directory)
    best = float("inf")
    with online_run(config, directory) as run, (directory / "history.csv").open("x", newline="") as handle:
        identity = None if run is None else {"entity": run.entity, "project": run.project, "id": run.id}
        if run is not None:
            run.define_metric("epoch")
            run.define_metric("train/*", step_metric="epoch")
            run.define_metric("val/*", step_metric="epoch")
            run.summary["training_chunks"] = len(dataset)
            run.summary["checkpoint"] = str(directory / "checkpoint")
            logging.info("Online W&B run: %s", run.url)
        writer = csv.DictWriter(handle, fieldnames=("epoch", "training_nll", "validation_standardized_crps"))
        writer.writeheader()
        for epoch in range(1, config.epochs + 1):
            loss = train_epoch(model, loader, optimizer, config)
            # Choose checkpoints by the same whole-file, train-standardized CRPS
            # criterion as PIC-VAE, rather than by the optimized likelihood loss.
            score = validation_standardized_crps(model, validation, config)
            assert torch.isfinite(torch.tensor(score)), "Nonfinite validation CRPS"
            writer.writerow({"epoch": epoch, "training_nll": loss, "validation_standardized_crps": score})
            handle.flush()
            if score < best:
                best = score
                best_epoch = epoch
                # Gate/no-gate evaluation both load this exact same checkpoint.
                save_checkpoint(model, directory / "checkpoint", config, epoch, score, identity)
            if run is not None:
                run.log({"epoch": epoch, "train/nll": loss, "val/standardized_crps": score})
                run.summary.update({"best_epoch": best_epoch, "best_validation_standardized_crps": best})
            logging.info("Epoch %s/%s: NLL=%.6g; validation standardized CRPS=%.6g; best=%.6g", epoch, config.epochs, loss, score, best)
    logging.info("Saved best shared model: %s", directory / "checkpoint")


if __name__ == "__main__":
    main()
