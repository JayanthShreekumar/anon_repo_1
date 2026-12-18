"""Core abduction--action--prediction operations for RQ3."""

from __future__ import annotations

import torch


def descendants_of(flow, node_name: str) -> set[str]:
    """Return all contemporaneous descendants of ``node_name``."""

    if node_name not in flow.node_index:
        raise ValueError(f"Unknown node {node_name!r}")
    children = {name: [] for name in flow.node_names}
    for child, parents in flow.parents.items():
        for parent in parents:
            children[parent].append(child)

    descendants: set[str] = set()
    pending = list(children[node_name])
    while pending:
        child = pending.pop()
        if child not in descendants:
            descendants.add(child)
            pending.extend(children[child])
    return descendants


def sample_posterior(
    mean: torch.Tensor,
    logvar: torch.Tensor,
    num_samples: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw reparameterized posterior innovations and return their base noise."""

    if mean.shape != logvar.shape:
        raise ValueError("mean and logvar must have identical shapes")
    if mean.ndim != 4 or mean.shape[0] != 1:
        raise ValueError("posterior tensors must have shape [1,K,N_observed,D]")
    if num_samples < 1:
        raise ValueError("num_samples must be positive")

    standard_normal = torch.randn(
        (num_samples, *mean.shape[1:]),
        dtype=mean.dtype,
        device=mean.device,
        generator=generator,
    )
    samples = mean.expand_as(standard_normal) + torch.exp(
        0.5 * logvar
    ).expand_as(standard_normal) * standard_normal
    return samples, standard_normal


def action_state_under_control_history(
    flow,
    *,
    node_name: str,
    action_epsilon: torch.Tensor,
    baseline_z: torch.Tensor,
    final_regime: torch.Tensor | None,
) -> torch.Tensor:
    """Map an alternative node innovation through the baseline final context."""

    if baseline_z.ndim != 4 or baseline_z.shape[1] < 2:
        raise ValueError("baseline_z must have shape [S,K,N,D] with K >= 2")
    if action_epsilon.shape != (
        baseline_z.shape[0],
        flow.latent_dim,
    ):
        raise ValueError("action_epsilon must have shape [S,D]")

    node_index = flow.node_index[node_name]
    return flow.transition_node(
        node_name,
        action_epsilon,
        baseline_z[:, -1].clone(),
        baseline_z[:, -2, node_index],
        regime=final_regime,
    )["z"]


def rollout_final_intervention(
    flow,
    *,
    epsilon: torch.Tensor,
    baseline_z: torch.Tensor,
    intervention_node: str,
    intervention_z: torch.Tensor,
    final_regime: torch.Tensor | None,
) -> torch.Tensor:
    """Replace one final state and recompute that window in topological order.

    All non-intervened observed nodes retain the innovations abducted from the
    baseline trajectory. Deterministic nodes are recomputed from their altered
    parent context. Earlier windows are copied unchanged.
    """

    if epsilon.ndim != 4 or baseline_z.ndim != 4:
        raise ValueError("epsilon and baseline_z must be four-dimensional")
    if epsilon.shape[0:2] != baseline_z.shape[0:2]:
        raise ValueError("epsilon and baseline_z must share sample/window axes")
    if baseline_z.shape[1] < 2:
        raise ValueError("counterfactual rollout requires at least two windows")
    expected_action = (baseline_z.shape[0], flow.latent_dim)
    if intervention_z.shape != expected_action:
        raise ValueError(
            f"intervention_z must have shape {expected_action}, "
            f"got {tuple(intervention_z.shape)}"
        )

    final_states = baseline_z.new_zeros(
        baseline_z.shape[0], len(flow.node_names), flow.latent_dim
    )
    for node_name in flow.node_names:
        graph_index = flow.node_index[node_name]
        if node_name == intervention_node:
            value = intervention_z
        elif node_name in flow.observed_node_index:
            observed_index = flow.observed_node_index[node_name]
            value = flow.transition_node(
                node_name,
                epsilon[:, -1, observed_index],
                final_states,
                baseline_z[:, -2, graph_index],
                regime=final_regime,
            )["z"]
        else:
            value = flow.transition_deterministic_node(
                node_name,
                final_states,
                baseline_z[:, -2, graph_index],
                regime=final_regime,
            )["z"]
        final_states[:, graph_index] = value

    result = baseline_z.clone()
    result[:, -1] = final_states
    return result


def assert_counterfactual_invariants(
    flow,
    *,
    baseline_z: torch.Tensor,
    counterfactual_z: torch.Tensor,
    intervention_node: str,
    intervention_z: torch.Tensor,
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> None:
    """Verify the action, unchanged history, and unchanged non-descendants."""

    torch.testing.assert_close(
        counterfactual_z[:, :-1],
        baseline_z[:, :-1],
        atol=0.0,
        rtol=0.0,
        msg="Counterfactual rollout changed pre-action history",
    )
    node_index = flow.node_index[intervention_node]
    torch.testing.assert_close(
        counterfactual_z[:, -1, node_index],
        intervention_z,
        atol=0.0,
        rtol=0.0,
        msg="Counterfactual rollout did not preserve the intervention state",
    )
    descendants = descendants_of(flow, intervention_node)
    unaffected = [
        flow.node_index[name]
        for name in flow.node_names
        if name != intervention_node and name not in descendants
    ]
    if unaffected:
        torch.testing.assert_close(
            counterfactual_z[:, -1, unaffected],
            baseline_z[:, -1, unaffected],
            atol=atol,
            rtol=rtol,
            msg="Counterfactual rollout changed a non-descendant",
        )
