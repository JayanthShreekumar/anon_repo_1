#!/usr/bin/env python3
"""Entry point for graph-driven WR state-space SCM-flow experiments."""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GraphNode:
    name: str
    label: str
    channels: tuple[str, ...]
    kind: str = "observed"

    @property
    def is_observed(self) -> bool:
        return self.kind == "observed"


@dataclass(frozen=True)
class StateSpaceSettings:
    temporal_self_edges: bool
    default_sample_rate_hz: float
    default_context_seconds: float
    default_stride_seconds: float
    default_chunk_length: int
    default_regular_chunk_stride: int
    default_transition_chunk_stride: int
    contemporaneous: bool = True


@dataclass(frozen=True)
class CausalGraph:
    name: str
    description: str
    latent_dim: int
    nodes: dict[str, GraphNode]
    edges: tuple[tuple[str, str], ...]
    target_node: str | None
    masked_reconstruction_nodes: tuple[str, ...]
    state_space: StateSpaceSettings

    @property
    def active_edges(self) -> tuple[tuple[str, str], ...]:
        """Conditioning edges; retain declared topology for stable tensor order."""
        return self.edges if self.state_space.contemporaneous else ()

    def parents(self) -> dict[str, list[str]]:
        parents: dict[str, list[str]] = {node: [] for node in self.nodes}
        for source, target in self.active_edges:
            parents[target].append(source)
        return parents

    def children(self) -> dict[str, list[str]]:
        children: dict[str, list[str]] = {node: [] for node in self.nodes}
        for source, target in self.active_edges:
            children[source].append(target)
        return children

    def topological_order(self) -> list[str]:
        indegree = {node: 0 for node in self.nodes}
        children: dict[str, list[str]] = defaultdict(list)
        for source, target in self.edges:
            children[source].append(target)
            indegree[target] += 1

        ready = deque([node for node in self.nodes if indegree[node] == 0])
        order = []
        while ready:
            node = ready.popleft()
            order.append(node)
            for child in children[node]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)

        if len(order) != len(self.nodes):
            raise ValueError("Graph contains a cycle; the SCM requires a DAG.")
        return order

    def channel_order(self) -> list[str]:
        channels = []
        for node_name in self.topological_order():
            channels.extend(self.nodes[node_name].channels)
        return channels

    def to_summary_dict(self) -> dict[str, Any]:
        parents = self.parents()
        return {
            "name": self.name,
            "description": self.description,
            "latent_dim": self.latent_dim,
            "topological_order": self.topological_order(),
            "target_node": self.target_node,
            "masked_reconstruction_nodes": list(self.masked_reconstruction_nodes),
            "temporal_self_edges": self.state_space.temporal_self_edges,
            "contemporaneous": self.state_space.contemporaneous,
            "default_sample_rate_hz": self.state_space.default_sample_rate_hz,
            "default_context_seconds": self.state_space.default_context_seconds,
            "default_stride_seconds": self.state_space.default_stride_seconds,
            "default_chunk_length": self.state_space.default_chunk_length,
            "default_regular_chunk_stride": self.state_space.default_regular_chunk_stride,
            "default_transition_chunk_stride": (
                self.state_space.default_transition_chunk_stride
            ),
            "channel_order_by_topology": self.channel_order(),
            "nodes": {
                name: {
                    "label": node.label,
                    "kind": node.kind,
                    "channels": list(node.channels),
                    "parents": parents[name],
                }
                for name, node in self.nodes.items()
            },
            "edges": [list(edge) for edge in self.active_edges],
            "declared_edges": [list(edge) for edge in self.edges],
        }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run or inspect a TOML-configured WR state-space ICM-VAE."
    )
    parser.add_argument(
        "--graph",
        type=Path,
        default=Path("configs/wr_engine_graph.toml"),
        help="Path to a TOML graph config.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help=(
            "Override training.device for this run (for example: cpu, cuda, "
            "or cuda:1). Defaults to the TOML setting."
        ),
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Override experiment.name for this run.",
    )
    parser.add_argument("--default-sample-rate-hz", type=float, default=None)
    parser.add_argument("--default-context-seconds", type=float, default=None)
    parser.add_argument("--default-stride-seconds", type=float, default=None)
    parser.add_argument("--default-chunk-length", type=int, default=None)
    parser.add_argument("--default-regular-chunk-stride", type=int, default=None)
    parser.add_argument("--default-transition-chunk-stride", type=int, default=None)
    parser.add_argument("--latent-dim", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--masked-target-z-kl-weight", type=float, default=None)
    parser.add_argument("--z-kl-weight", type=float, default=None)
    parser.add_argument("--epsilon-kl-weight", type=float, default=None)
    parser.add_argument("--free-bits-nats", type=float, default=None)
    parser.add_argument(
        "--mode",
        choices=("train", "summary", "check-data"),
        default="train",
        help="train runs the full pipeline; check-data only inspect configuration.",
    )
    parser.add_argument(
        "--print-json",
        action="store_true",
        help="Print the validated graph summary as JSON.",
    )
    return parser.parse_args(argv)


def load_toml_config(path: Path) -> dict[str, Any]:
    if path.suffix.lower() != ".toml":
        raise ValueError(f"Unsupported graph config format {path.suffix!r}; use TOML.")
    if not path.exists():
        raise FileNotFoundError(f"Graph config does not exist: {path}")

    with path.open("rb") as handle:
        return tomllib.load(handle)


def apply_cli_overrides(
    raw_config: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    overrides = {
        "experiment": {"name": args.run_name},
        "training": {"device": args.device},
        "state_space": {
            "default_sample_rate_hz": args.default_sample_rate_hz,
            "default_context_seconds": args.default_context_seconds,
            "default_stride_seconds": args.default_stride_seconds,
            "default_chunk_length": args.default_chunk_length,
            "default_regular_chunk_stride": args.default_regular_chunk_stride,
            "default_transition_chunk_stride": (
                args.default_transition_chunk_stride
            ),
        },
        "model": {
            "latent_dim": args.latent_dim,
            "hidden_dim": args.hidden_dim,
        },
        "loss": {
            "masked_target_z_kl_weight": args.masked_target_z_kl_weight,
            "z_kl_weight": args.z_kl_weight,
            "epsilon_kl_weight": args.epsilon_kl_weight,
            "free_bits_nats": args.free_bits_nats,
        },
    }
    for section_name, section_overrides in overrides.items():
        section = require_table(raw_config, section_name)
        for key, value in section_overrides.items():
            if value is not None:
                section[key] = value


def load_graph_config(
    path: Path,
    raw_config: dict[str, Any] | None = None,
) -> CausalGraph:
    config = load_toml_config(path) if raw_config is None else raw_config

    graph_cfg = require_table(config, "graph")
    model_cfg = require_table(config, "model")
    state_cfg = config.get("state_space", {})
    contemporaneous = state_cfg.get("contemporaneous", True)
    if not isinstance(contemporaneous, bool):
        raise ValueError("state_space.contemporaneous must be a boolean.")
    nodes_cfg = require_table(config, "nodes")
    latent_dim = int(require_value(model_cfg, "latent_dim"))
    if latent_dim < 1:
        raise ValueError("model.latent_dim must be >= 1.")

    node_names = require_str_list(graph_cfg, "nodes")
    if len(set(node_names)) != len(node_names):
        raise ValueError("graph.nodes contains duplicate names.")

    nodes = {}
    for node_name in node_names:
        node_cfg = require_table(nodes_cfg, node_name)
        kind = node_cfg.get("kind", "observed")
        if not isinstance(kind, str) or kind not in {
            "observed",
            "latent_deterministic",
        }:
            raise ValueError(
                f"nodes.{node_name}.kind must be 'observed' or "
                "'latent_deterministic'."
            )
        channels = tuple(require_str_list(node_cfg, "channels"))
        if kind == "observed" and not channels:
            raise ValueError(f"nodes.{node_name}.channels must not be empty.")
        if kind == "latent_deterministic" and channels:
            raise ValueError(
                f"nodes.{node_name}.channels must be empty for a "
                "latent_deterministic node."
            )
        nodes[node_name] = GraphNode(
            name=node_name,
            label=str(node_cfg.get("label", node_name)),
            channels=channels,
            kind=kind,
        )

    edges = tuple(parse_edges(graph_cfg.get("edges", []), set(node_names)))
    parent_names = {name: [] for name in node_names}
    for source, target in edges:
        parent_names[target].append(source)
    for node in nodes.values():
        if node.kind == "latent_deterministic" and not parent_names[node.name]:
            raise ValueError(
                f"nodes.{node.name} is latent_deterministic and must have at "
                "least one parent."
            )

    target_node = graph_cfg.get("target_node")
    if target_node is not None and target_node not in nodes:
        raise ValueError(f"graph.target_node {target_node!r} is not in graph.nodes.")
    if target_node is not None and not nodes[target_node].is_observed:
        raise ValueError("graph.target_node must be an observed node.")

    raw_masked_nodes = graph_cfg.get("masked_reconstruction_nodes", [])
    if not isinstance(raw_masked_nodes, list | tuple):
        raise ValueError("graph.masked_reconstruction_nodes must be a list of strings.")
    masked_nodes = tuple(raw_masked_nodes)
    for node_name in masked_nodes:
        if not isinstance(node_name, str):
            raise ValueError("graph.masked_reconstruction_nodes must be a list of strings.")
        if node_name not in nodes:
            raise ValueError(
                f"graph.masked_reconstruction_nodes contains unknown node {node_name!r}."
            )
        if not nodes[node_name].is_observed:
            raise ValueError(
                "graph.masked_reconstruction_nodes must contain only observed "
                f"nodes; {node_name!r} is {nodes[node_name].kind}."
            )

    graph = CausalGraph(
        name=str(graph_cfg.get("name", path.stem)),
        description=str(graph_cfg.get("description", "")),
        latent_dim=latent_dim,
        nodes=nodes,
        edges=edges,
        target_node=str(target_node) if target_node is not None else None,
        masked_reconstruction_nodes=masked_nodes,
        state_space=StateSpaceSettings(
            contemporaneous=contemporaneous,
            temporal_self_edges=bool(state_cfg.get("temporal_self_edges", True)),
            default_sample_rate_hz=float(state_cfg.get("default_sample_rate_hz", 2.0)),
            default_context_seconds=float(state_cfg.get("default_context_seconds", 30.0)),
            default_stride_seconds=float(state_cfg.get("default_stride_seconds", 5.0)),
            default_chunk_length=int(state_cfg.get("default_chunk_length", 16)),
            default_regular_chunk_stride=int(
                state_cfg.get("default_regular_chunk_stride", 16)
            ),
            default_transition_chunk_stride=int(
                state_cfg.get("default_transition_chunk_stride", 1)
            ),
        ),
    )
    graph.topological_order()
    validate_unique_channels(graph)
    return graph


def parse_edges(raw_edges: Any, node_names: set[str]) -> list[tuple[str, str]]:
    if not isinstance(raw_edges, list):
        raise ValueError("graph.edges must be a list of [source, target] pairs.")

    edges = []
    seen = set()
    for index, edge in enumerate(raw_edges):
        if not isinstance(edge, list | tuple) or len(edge) != 2:
            raise ValueError(f"graph.edges[{index}] must be [source, target].")
        source, target = str(edge[0]), str(edge[1])
        if source not in node_names:
            raise ValueError(f"graph.edges[{index}] has unknown source {source!r}.")
        if target not in node_names:
            raise ValueError(f"graph.edges[{index}] has unknown target {target!r}.")
        if source == target:
            raise ValueError(
                f"graph.edges[{index}] is a self edge. Use state_space.temporal_self_edges "
                "for z_i,k-1 -> z_i,k."
            )
        if (source, target) in seen:
            raise ValueError(f"graph.edges[{index}] duplicates edge {source}->{target}.")
        seen.add((source, target))
        edges.append((source, target))
    return edges


def validate_unique_channels(graph: CausalGraph) -> None:
    owner_by_channel = {}
    for node in graph.nodes.values():
        for channel in node.channels:
            previous = owner_by_channel.get(channel)
            if previous is not None:
                raise ValueError(
                    f"Channel {channel!r} appears in both nodes {previous!r} and {node.name!r}."
                )
            owner_by_channel[channel] = node.name


def require_table(mapping: dict[str, Any], key: str) -> dict[str, Any]:
    value = mapping.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Missing required table [{key}].")
    return value


def require_value(mapping: dict[str, Any], key: str) -> Any:
    if key not in mapping:
        raise ValueError(f"Missing required key {key!r}.")
    return mapping[key]


def require_str_list(mapping: dict[str, Any], key: str) -> list[str]:
    value = require_value(mapping, key)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{key!r} must be a list of strings.")
    return value


def print_text_summary(graph: CausalGraph) -> None:
    parents = graph.parents()
    print(f"Graph: {graph.name}")
    if graph.description:
        print(f"Description: {graph.description}")
    print(f"Topological order: {' -> '.join(graph.topological_order())}")
    print(f"Shared latent_dim: {graph.latent_dim}")
    print(f"Temporal self edges: {graph.state_space.temporal_self_edges}")
    print(f"Contemporaneous edges: {graph.state_space.contemporaneous}")
    print(f"Target node: {graph.target_node or '<none>'}")
    print()
    print("Nodes:")
    for node_name in graph.topological_order():
        node = graph.nodes[node_name]
        parent_text = ", ".join(parents[node_name]) if parents[node_name] else "<root>"
        channel_text = ", ".join(node.channels)
        print(
            f"  {node.name}: kind={node.kind}, parents=[{parent_text}], "
            f"channels=[{channel_text}]"
        )
    print()
    print("Edges:")
    for source, target in graph.active_edges:
        print(f"  {source} -> {target}")


def check_data_channels(
    args: argparse.Namespace,
    graph: CausalGraph,
    config: Any,
) -> None:
    from data.wr_state_space_dataset import make_wr_dataloaders

    loaders = make_wr_dataloaders(
        data_dir=config.data_dir,
        boundaries_csv=config.boundaries_csv,
        splits=config.splits,
        train_split=config.train_split,
        batch_size=config.batch_size,
        shuffle_train=False,
        shuffle_eval=False,
        num_workers=0,
        graph_config=args.graph,
        sample_rate_hz=config.sample_rate_hz,
        window_seconds=config.window_seconds,
        stride_seconds=config.stride_seconds,
        chunk_length=config.chunk_length,
        regular_chunk_stride=config.regular_chunk_stride,
        transition_chunk_stride=config.transition_chunk_stride,
        normalize=config.normalize,
    )
    graph_channels = set(graph.channel_order())
    print()
    print("Data check:")
    print(f"  data_dir: {config.data_dir}")
    print(f"  boundaries_csv: {config.boundaries_csv}")
    print(f"  splits: {list(config.splits)}")
    print(f"  train_split: {config.train_split}")
    print(f"  batch_size: {config.batch_size}")
    if config.scm_condition_on_regime:
        print(
            "  scm_regime_conditioning: "
            f"enabled, embedding_dim={config.scm_regime_embedding_dim}"
        )
    else:
        print("  scm_regime_conditioning: disabled")
    if config.streaming_evaluation_enabled:
        print(
            "  streaming_masked_evaluation: "
            f"every={config.streaming_evaluation_every}, "
            f"samples={config.streaming_evaluation_num_samples}, "
            f"batch_size={config.streaming_evaluation_batch_size}, "
            f"transition_stride={config.stride_seconds:g}s, "
            "threshold_percentile="
            f"{config.streaming_evaluation_threshold_percentile:g}, "
            f"intervals={list(config.streaming_evaluation_interval_levels)}, "
            f"plot_every={config.streaming_evaluation_plot_every}"
        )
    else:
        print("  streaming_masked_evaluation: disabled")

    reference_dataset = loaders[config.train_split].dataset
    reference_shape = (
        config.batch_size,
        reference_dataset.chunk_length,
        len(reference_dataset.channels),
        reference_dataset.window_samples,
    )
    print("  shared dataloader settings:")
    print(f"    sample_rate_hz: {reference_dataset.sample_rate_hz}")
    print(f"    window_samples: {reference_dataset.window_samples}")
    print(f"    stride_samples: {reference_dataset.stride_samples}")
    print(f"    chunk_length: {reference_dataset.chunk_length}")
    print(f"    regular_chunk_stride: {reference_dataset.regular_chunk_stride}")
    print(f"    transition_chunk_stride: {reference_dataset.transition_chunk_stride}")
    print(f"    channels: {reference_dataset.channels}")
    print(f"    expected batch x shape: {reference_shape}")

    for split in config.splits:
        dataset = loaders[split].dataset
        dataset_channels = set(dataset.channels)
        missing_from_data = sorted(graph_channels - dataset_channels)
        extra_in_data = sorted(dataset_channels - graph_channels)
        if missing_from_data or extra_in_data:
            raise ValueError(
                f"Graph/data channel mismatch for split={split!r}: "
                f"missing_from_data={missing_from_data}, extra_in_data={extra_in_data}"
            )
        if dataset.channels != reference_dataset.channels:
            raise ValueError(
                f"Split {split!r} channel order differs from train split: "
                f"{dataset.channels} != {reference_dataset.channels}"
            )
        if (
            dataset.sample_rate_hz != reference_dataset.sample_rate_hz
            or dataset.window_samples != reference_dataset.window_samples
            or dataset.stride_samples != reference_dataset.stride_samples
            or dataset.chunk_length != reference_dataset.chunk_length
            or dataset.regular_chunk_stride != reference_dataset.regular_chunk_stride
            or dataset.transition_chunk_stride != reference_dataset.transition_chunk_stride
        ):
            raise ValueError(f"Split {split!r} dataloader settings differ from train split.")

        print()
        print(f"  [{split}]")
        print(f"    runs: {len(dataset.runs)}")
        print(f"    chunks: {len(dataset)}")
        print(f"    batches: {len(loaders[split])}")
        print(f"    oversample_transitions: {dataset.oversample_transitions}")


def main() -> int:
    args = parse_args()
    try:
        raw_config = load_toml_config(args.graph)
        apply_cli_overrides(raw_config, args)

        from exp import WRSCMFlowExperiment, load_experiment_config

        config = load_experiment_config(args.graph, raw_config=raw_config)
        graph = load_graph_config(args.graph, raw_config=raw_config)
        if args.print_json:
            print(json.dumps(graph.to_summary_dict(), indent=2))
            return 0
        if args.mode == "summary":
            print_text_summary(graph)
            return 0
        if args.mode == "check-data":
            print_text_summary(graph)
            check_data_channels(args, graph, config)
            return 0
        experiment = WRSCMFlowExperiment(config, raw_config)
        metrics = experiment.fit()
        print()
        print("Final metrics:")
        print(json.dumps(metrics, indent=2))
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
