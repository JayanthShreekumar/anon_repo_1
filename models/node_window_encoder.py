"""Node-local window encoder/decoder modules for the WR state-space model.

The active encoder path is intentionally simple:

    x [B, K, C, T]
        -> node-local full-window flattening
        -> shared full-window MLP
    -> mu_epsilon, logvar_epsilon [B, K, num_observed_nodes, latent_dim]

`B` is a minibatch of chunks and `K` is the number of contiguous windows in
each chunk. The encoder folds neither nodes nor windows into a shared attention
sequence, so it cannot leak information across nodes or across state-space time.
It also does not receive regime ids; optional regime behavior is modeled in the
structural flow and temporal prior, not in this measurement encoder/decoder.

The encoder and decoder reuse one MLP across graph nodes, optionally with a
node identity embedding. Sharing weights does not mix values across nodes:
each node-window is still extracted and processed independently.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from main import load_graph_config


@dataclass(frozen=True)
class NodeSpec:
    """Tensor metadata for one graph node/sensor group.

    The TOML graph identifies channels by name, but the dataloader returns a
    dense tensor whose channel axis is positional. `channel_indices` is the
    bridge between those two views: it tells the model which positions on the
    input channel axis belong to this graph node.
    """

    name: str
    channels: tuple[str, ...]
    channel_indices: tuple[int, ...]
    kind: str = "observed"
    graph_index: int | None = None
    observed_index: int | None = None

    @property
    def is_observed(self) -> bool:
        return self.kind == "observed"


def load_node_specs(graph_path: str | Path, dataset_channels: list[str]) -> list[NodeSpec]:
    """Load graph node specs and map graph channels to dataloader tensor indices.

    Example:
        TOML says node R has channels ["RPMport"].
        The dataloader says its channel order is
        ["HirthThrottleP", "AirTemp1", "RPMport", ...].
        This function maps "RPMport" -> tensor channel index 2.

    The returned list is in graph topological order. That same order is used by
    the SCM-flow module, so node axis position `n` consistently means the same
    graph node in encoder, SCM, and decoder tensors.
    """

    graph = load_graph_config(Path(graph_path))

    # Build a name -> integer-position lookup for the actual tensor that will
    # come from the dataloader. The model cannot index tensors by channel name;
    # it needs integer positions on x[:, :, channel, :].
    index_by_channel = {channel: idx for idx, channel in enumerate(dataset_channels)}
    specs = []
    observed_index = 0
    for graph_index, node_name in enumerate(graph.topological_order()):
        node = graph.nodes[node_name]

        # Fail early if the graph asks for a raw channel that the dataloader did
        # not put in the tensor. This is safer than silently training with a
        # missing sensor group or wrong channel order.
        missing = [channel for channel in node.channels if channel not in index_by_channel]
        if missing:
            raise ValueError(f"Graph node {node_name!r} has channels not in data: {missing}")

        # Store both names and indices:
        # - names are useful for debugging/logging;
        # - indices are what the encoder uses for x.index_select(...).
        specs.append(
            NodeSpec(
                name=node_name,
                channels=tuple(node.channels),
                channel_indices=tuple(index_by_channel[channel] for channel in node.channels),
                kind=node.kind,
                graph_index=graph_index,
                observed_index=observed_index if node.is_observed else None,
            )
        )
        if node.is_observed:
            observed_index += 1
    return specs


def make_mlp(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    num_hidden_layers: int = 2,
) -> nn.Sequential:
    """Build a plain feed-forward MLP.

    `num_hidden_layers` counts the hidden Linear+GELU blocks before the final
    output layer. The previous implementation used two hidden layers.
    """

    if num_hidden_layers < 1:
        raise ValueError("num_hidden_layers must be >= 1")

    layers: list[nn.Module] = [
        nn.Linear(input_dim, hidden_dim),
        nn.GELU(),
    ]
    for _ in range(num_hidden_layers - 1):
        layers.extend(
            [
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
            ]
        )
    layers.append(nn.Linear(hidden_dim, output_dim))
    return nn.Sequential(*layers)


def init_logvar_head(layer: nn.Linear, initial_logvar: float) -> None:
    """Initialize one posterior log-variance head near deterministic output."""

    nn.init.zeros_(layer.weight)
    nn.init.constant_(layer.bias, float(initial_logvar))


class NodeWindowEncoder(nn.Module):
    """Encode each node/window independently into q(epsilon_i,k | W_i,k).

    Input shape:

        x: [B, K, C, T]

    where:
        B = number of chunks in the minibatch
        K = number of contiguous windows per chunk
        C = total raw channels in dataloader order
        T = samples inside one window

    Output tensors:

        mu_epsilon:     [B, K, N_obs, D]
        logvar_epsilon: [B, K, N_obs, D]

    where:
        N_obs = number of observed graph nodes
        D = shared latent_dim used for every node

    The raw values for one node-window are flattened in time order and projected
    by one shared MLP. This preserves within-window position: sample 0, sample
    1, ..., sample T-1 remain distinct input coordinates. That is important for
    the VAE reconstruction path because mean-pooling patch embeddings can make
    windows with different temporal layouts look too similar.

    No-leakage rule:
        A node is encoded only from its own raw channels. Windows and chunks are
        never folded into a sequence for attention or recurrence here. Temporal
        dynamics across K are left to the SCM-flow module. Regime ids are also
        not supplied here; they condition the SCM prior only.

    These are posterior parameters for node-local exogenous innovations. A
    reparameterized epsilon sample is passed through the forward structural
    flow to construct the causal states z. Consequently, all cross-node and
    temporal mixing occurs after this encoder, inside the graph mechanisms.
    """

    def __init__(
        self,
        node_specs: list[NodeSpec],
        window_samples: int,
        latent_dim: int,
        hidden_dim: int = 64,
        num_hidden_layers: int = 2,
        use_node_embedding: bool = True,
        min_logvar: float = -8.0,
        max_logvar: float = 4.0,
        initial_logvar: float = -6.0,
    ) -> None:
        super().__init__()
        if not node_specs:
            raise ValueError("node_specs must not be empty")
        if window_samples < 1:
            raise ValueError("window_samples must be >= 1")
        if latent_dim < 1:
            raise ValueError("latent_dim must be >= 1")
        if num_hidden_layers < 1:
            raise ValueError("num_hidden_layers must be >= 1")
        if min_logvar > max_logvar:
            raise ValueError("min_logvar must be <= max_logvar")

        # Only observed nodes have measurement windows and exogenous posterior
        # parameters. Deterministic latent nodes remain on the SCM's z axis but
        # are deliberately absent from the encoder's epsilon axis.
        self.all_node_specs = node_specs
        self.node_specs = [spec for spec in node_specs if spec.is_observed]
        if not self.node_specs:
            raise ValueError("node_specs must contain at least one observed node")

        # `window_samples` is T: the number of resampled time samples inside one
        # dataloader window. Example: 20 seconds at 2 Hz -> T = 40.
        self.window_samples = int(window_samples)

        # Every causal state uses the same latent size D from [model].latent_dim.
        # This keeps the dense SCM tensor shape simple: [B, K, N, D].
        self.latent_dim = int(latent_dim)
        self.num_hidden_layers = int(num_hidden_layers)
        self.min_logvar = float(min_logvar)
        self.max_logvar = float(max_logvar)

        # Different graph nodes may have different numbers of raw channels. For
        # example, R could later have port/starboard RPM while C has one
        # throttle channel.
        self.max_node_channels = max(
            len(spec.channel_indices) for spec in self.node_specs
        )

        # A flattened full node window contains:
        #
        #     node_channels * window_samples
        #
        # values. All nodes are zero-padded to this common width before the
        # shared MLP, so one projection can be reused across the graph.
        self.window_value_dim = self.max_node_channels * self.window_samples

        # Shared feature encoder step 1. This projects the entire node-local
        # window at once. Unlike the previous patch-mean encoder, this does not
        # average over time and therefore keeps absolute position inside the
        # window available to the latent code.
        #
        # Important: do not apply LayerNorm across the samples inside one
        # node-window here. The dataloader has already normalized each channel
        # using train-set mean/std. A per-window LayerNorm would remove the
        # absolute level of a flat one-channel signal, making low EGT windows
        # look too similar to high EGT windows before the encoder sees them.
        # self.input_norm = nn.LayerNorm(self.window_value_dim)
        self.input_norm = nn.Identity()
        self.input_projection = nn.Linear(self.window_value_dim, hidden_dim)

        # Optional learned node identity. Without this, the shared encoder sees
        # only normalized numeric windows. With this, it can learn that the same
        # local pattern may mean different things for EGT, RPM, throttle, etc.
        # This does not leak raw values across nodes.
        self.node_embedding = (
            nn.Embedding(len(self.node_specs), hidden_dim)
            if use_node_embedding
            else None
        )

        # Shared MLP maps the projected full-window feature into the hidden
        # representation used by the final latent projection below.
        #
        # `num_hidden_layers` counts the full encoder backbone depth, including
        # the input_projection above:
        #
        #     num_hidden_layers = 1:
        #         input_window -> Linear(hidden_dim) -> GELU -> latent heads
        #
        #     num_hidden_layers = 2:
        #         input_window -> Linear(hidden_dim) -> GELU
        #                      -> Linear(hidden_dim) -> GELU -> latent heads
        #
        # The old fixed encoder was equivalent to num_hidden_layers = 2.
        feature_layers: list[nn.Module] = [nn.GELU()]
        for _ in range(self.num_hidden_layers - 1):
            feature_layers.extend(
                [
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                ]
            )
        self.feature_mlp = nn.Sequential(*feature_layers)

        # Shared direct-noise posterior heads:
        #
        #     h_i,k -> mu_epsilon_i,k
        #     h_i,k -> logvar_epsilon_i,k
        self.mu_epsilon_head = nn.Linear(hidden_dim, self.latent_dim)
        self.logvar_epsilon_head = nn.Linear(hidden_dim, self.latent_dim)
        init_logvar_head(self.logvar_epsilon_head, initial_logvar)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return node-local diagonal Gaussian posterior parameters.

        Parameters
        ----------
        x:
            Tensor with shape [batch, chunk_length, channels, window_samples].
        """

        if x.ndim != 4:
            raise ValueError("x must have shape [batch, chunk_length, channels, samples]")
        if x.shape[-1] != self.window_samples:
            raise ValueError(
                f"Expected {self.window_samples} samples per window, got {x.shape[-1]}"
            )

        # For every observed graph node, extract only that node's channels and
        # flatten each full node-window in time order.
        #
        # Each item returned by _node_window_values has shape:
        #
        #     [B, K, window_value_dim]
        #
        # This step is where we enforce node-local encoding: node R gets only
        # RPM channels, node Y gets only EGT channels, etc.
        node_window_values = [
            self._node_window_values(x, spec) for spec in self.node_specs
        ]

        # Stack node tensors along a new node axis:
        #
        #     list of N_obs tensors [B, K, window_value_dim]
        #       -> window_values [B, K, N_obs, window_value_dim]
        #
        # From this point forward, axis 2 is the observed-node axis.
        window_values = torch.stack(node_window_values, dim=2)
        _, _, num_nodes, _ = window_values.shape

        # Apply the same full-window projection to every node-window:
        #
        #     [B, K, N_obs, window_value_dim]
        #       -> [B, K, N_obs, hidden_dim]
        #
        # This is shared-weight feature extraction. Sharing weights does not mix
        # values across nodes; it only means the same projection rule is reused.
        h = self.input_projection(self.input_norm(window_values))

        if self.node_embedding is not None:
            node_ids = torch.arange(num_nodes, device=x.device)

            # Add one learned identity vector per graph node. Broadcasting shape:
            #
            #     node_embedding(node_ids): [N, hidden_dim]
            #     after [None, None, :, :]: [1, 1, N, hidden_dim]
            #
            # It is added to all B batches and all K windows for the same node.
            # This tells the shared encoder which physical sensor group it is
            # processing without giving it other nodes' raw data.
            h = h + self.node_embedding(node_ids)[None, None, :, :]

        # Shared MLP maps full-window features to a hidden representation:
        #
        #     [B, K, N, hidden_dim]
        #       -> [B, K, N, hidden_dim]
        h = self.feature_mlp(h)

        # Produce one exogenous-noise posterior for every node-window:
        #
        #     mu_epsilon:     [B, K, N_obs, latent_dim]
        #     logvar_epsilon: [B, K, N_obs, latent_dim]
        #
        # The training loop samples epsilon and sends it through the forward SCM:
        #
        #     epsilon_i,k -> F_i(epsilon_i,k; previous z_i, current parent z) -> z_i,k
        #
        # The encoder posterior itself remains factorized by node and window.
        mu_epsilon = self.mu_epsilon_head(h)
        logvar_epsilon = self.logvar_epsilon_head(h).clamp(
            self.min_logvar,
            self.max_logvar,
        )
        return {
            "mu_epsilon": mu_epsilon,
            "logvar_epsilon": logvar_epsilon,
        }

    def _node_window_values(
        self,
        x: torch.Tensor,
        spec: NodeSpec,
    ) -> torch.Tensor:
        # Convert the node's tensor channel positions into a tensor on the same
        # device as x so index_select works on CPU/GPU without device mismatch.
        channel_idx = torch.as_tensor(spec.channel_indices, device=x.device)

        # Select only this node's channels from the global dataloader tensor:
        #
        #     x:      [B, K, C, T]
        #     node_x: [B, K, C_i, T]
        #
        # C_i is the number of raw channels owned by this graph node.
        node_x = x.index_select(dim=2, index=channel_idx)

        # Flatten channels and time while preserving their order:
        #
        #     [B, K, C_i, T] -> [B, K, C_i * T]
        #
        # For one EGT channel with T=64, this is a length-64 vector. For a node
        # with two channels, this is a length-128 vector. The important point is
        # that the decoder can now receive a latent that was inferred from the
        # whole ordered window, not from an order-weak average of patch features.
        batch, chunk_length, node_channels, _ = node_x.shape
        values = node_x.reshape(batch, chunk_length, node_channels * self.window_samples)

        # One shared MLP handles every node. Nodes with fewer channels are
        # right-padded with zeros so their flattened windows have the same
        # width.
        pad_values = self.window_value_dim - values.shape[-1]
        if pad_values > 0:
            values = F.pad(values, (0, pad_values))
        return values


class NodeWindowDecoder(nn.Module):
    """Decode each observed-node latent back to its raw channels.

    This mirrors the encoder's node-local sharing pattern:

    - one decoder backbone is reused for every node;
    - each call receives only one node's sampled `z`;
    - optional node embeddings let the shared decoder distinguish node identity;
    - no operation mixes latents across the node axis.

    Regime ids are intentionally not passed to the decoder. If regime improves
    the decoded waveform, that information should first be represented in z by
    the encoder and made plausible by the regime-conditioned SCM prior.
    """

    def __init__(
        self,
        node_specs: list[NodeSpec],
        n_channels: int,
        window_samples: int,
        latent_dim: int,
        hidden_dim: int = 128,
        use_node_embedding: bool = True,
        num_hidden_layers: int = 2,
    ) -> None:
        super().__init__()
        if not node_specs:
            raise ValueError("node_specs must not be empty")
        self.node_specs = node_specs
        self.observed_node_specs = [spec for spec in node_specs if spec.is_observed]
        if not self.observed_node_specs:
            raise ValueError("node_specs must contain at least one observed node")
        self.spec_by_name = {spec.name: spec for spec in node_specs}
        self.node_index = {
            spec.name: (
                index if spec.graph_index is None else spec.graph_index
            )
            for index, spec in enumerate(node_specs)
        }
        self.decoder_index = {
            spec.name: index for index, spec in enumerate(self.observed_node_specs)
        }
        self.n_channels = int(n_channels)
        self.window_samples = int(window_samples)
        if latent_dim < 1:
            raise ValueError("latent_dim must be >= 1")
        if num_hidden_layers < 1:
            raise ValueError("num_hidden_layers must be >= 1")
        self.latent_dim = int(latent_dim)
        self.num_hidden_layers = int(num_hidden_layers)

        # Different nodes may own different numbers of raw channels. A shared
        # decoder needs one common output width, so it predicts enough values for
        # the widest node and narrower nodes take only their needed prefix.
        self.max_node_channels = max(
            len(spec.channel_indices) for spec in self.observed_node_specs
        )
        self.output_value_dim = self.max_node_channels * self.window_samples

        # Optional learned node identity. This is the decoder-side equivalent of
        # the encoder node embedding: it lets the shared MLP decode C/R/F/etc.
        # differently without reading any other node's latent values.
        self.node_embedding = (
            nn.Embedding(len(self.observed_node_specs), self.latent_dim)
            if use_node_embedding
            else None
        )

        # One shared decoder is applied independently to each node latent:
        #
        #     z_i,k -> reconstructed channels for node i
        #
        # Because the input tensor for each call is z[:, :, node_idx, :],
        # sharing these weights does not create cross-node leakage.
        self.decoder = make_mlp(
            self.latent_dim,
            hidden_dim,
            self.output_value_dim,
            num_hidden_layers=self.num_hidden_layers,
        )

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        """Decode dense latents with shape [B, K, num_nodes, latent_dim]."""

        if z.ndim != 4:
            raise ValueError("z must have shape [batch, chunk_length, nodes, latent_dim]")
        batch, chunk_length, num_nodes, _ = z.shape
        if num_nodes != len(self.node_specs):
            raise ValueError(f"Expected {len(self.node_specs)} nodes, got {num_nodes}")

        dense = z.new_zeros(batch, chunk_length, self.n_channels, self.window_samples)
        by_node = {}
        for spec in self.observed_node_specs:
            graph_index = self.node_index[spec.name]
            decoded = self.decode_node(spec.name, z[:, :, graph_index, :])

            by_node[spec.name] = decoded
            for local_idx, channel_idx in enumerate(spec.channel_indices):
                dense[:, :, channel_idx, :] = decoded[:, :, local_idx, :]

        return {"x_recon": dense, "by_node": by_node}

    def decode_node(self, node_name: str, z: torch.Tensor) -> torch.Tensor:
        """Decode one node without evaluating every other node decoder call.

        ``z`` has shape ``[batch, windows, latent_dim]`` and the result has
        shape ``[batch, windows, node_channels, window_samples]``. The gated
        online filter uses this for the prior samples of the node being tested.
        """

        if node_name not in self.spec_by_name:
            raise ValueError(f"Unknown node {node_name!r}")
        spec = self.spec_by_name[node_name]
        if not spec.is_observed:
            raise ValueError(
                f"Node {node_name!r} is {spec.kind} and has no decoder output"
            )
        if z.ndim != 3 or z.shape[-1] != self.latent_dim:
            raise ValueError(
                "z must have shape [batch, windows, latent_dim]; "
                f"got {tuple(z.shape)}"
            )

        node_idx = self.decoder_index[node_name]
        node_z = z
        if self.node_embedding is not None:
            node_id = torch.as_tensor(node_idx, device=z.device)
            node_z = node_z + self.node_embedding(node_id)[None, None, :]

        batch, chunk_length, _ = node_z.shape
        return self._decode_full_window_mlp(
            node_z=node_z,
            needed_values=len(spec.channel_indices) * self.window_samples,
            batch=batch,
            chunk_length=chunk_length,
            node_channels=len(spec.channel_indices),
        )

    def _decode_full_window_mlp(
        self,
        node_z: torch.Tensor,
        needed_values: int,
        batch: int,
        chunk_length: int,
        node_channels: int,
    ) -> torch.Tensor:
        decoded = self.decoder(node_z)

        # The shared decoder emits max_node_channels * window_samples values.
        # If this node owns fewer channels, discard the unused suffix.
        decoded = decoded[..., :needed_values]
        return decoded.view(
            batch,
            chunk_length,
            node_channels,
            self.window_samples,
        )
