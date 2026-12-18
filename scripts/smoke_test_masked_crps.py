#!/usr/bin/env python3
"""Focused smoke test for probabilistic masked reconstruction and streaming data."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data import WRStreamingWindowDataset
from losses import sample_crps
from main import load_graph_config
from models import GraphTemporalPrior, load_node_specs
from utils.plotter import streaming_node_reconstruction_figure
from utils.streaming_evaluation import _metrics_from_traces


def main() -> None:
    graph_path = REPO_ROOT / "configs" / "wr_engine_graph.toml"
    graph = load_graph_config(graph_path)
    channels = graph.channel_order()
    node_specs = load_node_specs(graph_path, channels)

    latent_dim = 4
    prior = GraphTemporalPrior(
        graph_path=graph_path,
        node_specs=node_specs,
        latent_dim=latent_dim,
        hidden_dim=8,
        num_hidden_layers=1,
    )
    prior.eval()

    batch_size, chunk_length = 2, 3
    z = torch.randn(batch_size, chunk_length, len(node_specs), latent_dim)
    target_name = graph.masked_reconstruction_nodes[0]
    target_graph_index = prior.node_index[target_name]
    target_observed_index = prior.observed_node_index[target_name]

    # A fresh prior starts at the configured narrow variance, and a child at
    # the first window must already depend on its current causal parents.
    prior_params = prior(z)
    torch.testing.assert_close(
        prior_params["logvar"],
        torch.full_like(prior_params["logvar"], -3.5),
    )
    child_name = next(
        name for name in prior.observed_node_names if prior.parents[name]
    )
    child_observed_index = prior.observed_node_index[child_name]
    parent_index = prior.node_index[prior.parents[child_name][0]]
    changed_parent = z.clone()
    changed_parent[:, 0, parent_index, :] += 10.0
    changed_initial_mean = prior(changed_parent)["mean"][
        :, 0, child_observed_index, :
    ]
    if torch.allclose(
        prior_params["mean"][:, 0, child_observed_index, :],
        changed_initial_mean,
    ):
        raise AssertionError("First-window child prior ignored its current parent")

    # Elapsed time is an opt-in prior context. Disabled priors ignore it, while
    # enabled priors require [batch,chunk] flight-center times and use hours as
    # one additional scalar mechanism input.
    center_sec = torch.arange(chunk_length, dtype=z.dtype).unsqueeze(0).expand(
        batch_size,
        -1,
    )
    ignored_time_params = prior(z, center_sec=center_sec + 3600.0)
    torch.testing.assert_close(prior_params["mean"], ignored_time_params["mean"])
    torch.testing.assert_close(prior_params["logvar"], ignored_time_params["logvar"])

    time_prior = GraphTemporalPrior(
        graph_path=graph_path,
        node_specs=node_specs,
        latent_dim=latent_dim,
        hidden_dim=8,
        num_hidden_layers=1,
        condition_on_elapsed_time=True,
    )
    try:
        time_prior(z)
    except ValueError as exc:
        assert "center_sec" in str(exc)
    else:
        raise AssertionError("Elapsed-time-conditioned prior accepted missing time")

    # Make the target predictor's first mean component a deterministic function
    # of only its final context column: scaled elapsed time.
    target_mechanisms = (
        time_prior.transition_mechanisms
        if time_prior.temporal_self_edges
        else time_prior.initial_mechanisms
    )
    target_transition = target_mechanisms[target_name]
    with torch.no_grad():
        for parameter in target_transition.parameters():
            parameter.zero_()
        target_transition[0].weight[0, -1] = 1.0
        target_transition[-1].weight[0, 0] = 1.0
        target_transition[-1].bias[latent_dim:].fill_(-3.5)

    timed_params = time_prior(z, center_sec=center_sec)
    later_center_sec = center_sec.clone()
    later_center_sec[:, -1] += 3600.0
    later_timed_params = time_prior(z, center_sec=later_center_sec)
    torch.testing.assert_close(
        timed_params["mean"][:, :-1, target_observed_index, :],
        later_timed_params["mean"][:, :-1, target_observed_index, :],
    )
    if torch.allclose(
        timed_params["mean"][:, -1, target_observed_index, :],
        later_timed_params["mean"][:, -1, target_observed_index, :],
    ):
        raise AssertionError("Target transition prior ignored elapsed flight time")

    timed_masked = time_prior.masked_states(
        z_observed=z,
        target_node_names=[target_name],
        center_sec=center_sec,
    )
    timed_sampled = time_prior.sample_masked_target_window(
        z_observed=z,
        target_node_names=[target_name],
        num_samples=3,
        center_sec=center_sec,
    )
    expected_target_mean = timed_params["mean"][
        :, -1, target_observed_index, :
    ]
    torch.testing.assert_close(
        timed_masked["mean"][:, -1, target_observed_index, :],
        expected_target_mean,
    )
    torch.testing.assert_close(
        timed_sampled["mean"][:, :, target_observed_index, :],
        expected_target_mean.unsqueeze(0).expand(3, -1, -1),
    )

    # Use two identically seeded generators. If the current observed target is
    # properly masked, changing only z_target,k cannot change its sampled output.
    generator_a = torch.Generator().manual_seed(41)
    sampled_a = prior.sample_masked_target_window(
        z_observed=z,
        target_node_names=[target_name],
        num_samples=7,
        generator=generator_a,
    )["z_window"]

    changed_current_target = z.clone()
    changed_current_target[:, -1, target_graph_index, :] += 1000.0
    generator_b = torch.Generator().manual_seed(41)
    sampled_b = prior.sample_masked_target_window(
        z_observed=changed_current_target,
        target_node_names=[target_name],
        num_samples=7,
        generator=generator_b,
    )["z_window"]
    torch.testing.assert_close(
        sampled_a[:, :, target_graph_index, :],
        sampled_b[:, :, target_graph_index, :],
        rtol=0.0,
        atol=0.0,
    )

    # Non-target current latents are context and must be copied unchanged into
    # every draw. The target itself should vary because target z is sampled.
    for node_index in range(len(node_specs)):
        if node_index == target_graph_index:
            continue
        expected = z[:, -1, node_index, :].unsqueeze(0).expand(7, -1, -1)
        torch.testing.assert_close(sampled_a[:, :, node_index, :], expected)
    assert float(sampled_a[:, :, target_graph_index, :].std().detach()) > 0.0

    # Two equally weighted draws at 0 and 2 evaluated at y=1 have CRPS 0.5.
    crps = sample_crps(
        samples=torch.tensor([[0.0], [2.0]]),
        observation=torch.tensor([1.0]),
    )
    torch.testing.assert_close(crps, torch.tensor([0.5]))

    # The first synthetic row represents state initialization and is NaN in all
    # prediction fields. Only the two scored rows may contribute to aggregate
    # reconstruction, coverage, width, and CRPS metrics.
    synthetic_file = {
        "file": "synthetic.txt",
        "time_sec": np.asarray([0.0, 1.0, 2.0], dtype=np.float32),
        "actual": np.asarray([[0.0], [1.0], [2.0]], dtype=np.float32),
        "median": np.asarray([[np.nan], [1.5], [1.5]], dtype=np.float32),
        "crps": np.asarray([[np.nan], [0.2], [0.4]], dtype=np.float32),
        "intervals": {
            50: {
                "lower": np.asarray([[np.nan], [1.0], [1.0]], dtype=np.float32),
                "upper": np.asarray([[np.nan], [2.0], [2.0]], dtype=np.float32),
            },
            90: {
                "lower": np.asarray([[np.nan], [0.0], [0.0]], dtype=np.float32),
                "upper": np.asarray([[np.nan], [3.0], [3.0]], dtype=np.float32),
            },
        },
        "initialization_samples": 1,
    }
    synthetic_file["metrics"] = _metrics_from_traces(
        synthetic_file,
        target_names=("EGTp",),
        interval_levels=(0.5, 0.9),
    )
    assert np.isclose(synthetic_file["metrics"]["crps"], 0.3)
    assert np.isclose(
        synthetic_file["metrics"]["masked_reconstruction_mse"],
        0.25,
    )
    assert np.isclose(synthetic_file["metrics"]["coverage_50"], 1.0)
    assert np.isclose(synthetic_file["metrics"]["interval_width_50"], 1.0)
    figure = streaming_node_reconstruction_figure(
        file_result=synthetic_file,
        target_indices=(0,),
        channel_names=("EGTp",),
        node_name="Y",
        split="val",
        epoch=1,
    )
    assert len(figure.axes) == 1
    assert len(figure.axes[0].lines) == 2
    from matplotlib import pyplot as plt

    plt.close(figure)

    test_files = sorted((REPO_ROOT / "datasets" / "wr_data" / "test").glob("*.txt"))
    if not test_files:
        raise FileNotFoundError(
            "No WR test files are available for rolling-data smoke test"
        )
    streaming = WRStreamingWindowDataset(
        file_path=test_files[0],
        channels=channels,
        channel_mean=np.zeros(len(channels), dtype=np.float32),
        channel_std=np.ones(len(channels), dtype=np.float32),
        sample_rate_hz=2.0,
        window_samples=4,
        streaming_stride_samples=2,
        normalize=False,
    )
    first = streaming[0]
    second = streaming[1]
    assert tuple(first["x"].shape) == (len(channels), 4)
    assert first["sample_indices"].tolist() == [0, 1, 2, 3]
    assert second["sample_indices"].tolist() == [2, 3, 4, 5]
    assert float(second["center_sec"] - first["center_sec"]) == 1.0
    assert streaming.initialization_end_seconds == 1.5
    assert streaming.first_score_seconds == 2.5

    print("masked target samples:", tuple(sampled_a.shape))
    print("initial prior parent conditioning: passed")
    print("elapsed-time prior conditioning: passed")
    print("two-draw CRPS:", float(crps.item()))
    print("synthetic streaming metrics:", synthetic_file["metrics"])
    print("first streaming window:", first["sample_indices"].tolist())
    print("second streaming window:", second["sample_indices"].tolist())
    print("smoke test passed")


if __name__ == "__main__":
    main()
