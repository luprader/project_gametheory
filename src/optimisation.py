"""Backward induction and strategy solvers for the alternating-move game."""

from dataclasses import dataclass
from typing import Literal

import networkx as nx
import numpy as np

from balance_puzzle import BeliefState, Measurement, Type, get_outcome
from game_theory import PayoffMode, payoff

__all__ = [
    "ExtensiveFormSolution",
    "InformationState",
    "PayoffVector",
    "StrategyAction",
    "solve_extensive_form",
]

type InformationState = tuple[int, int]
type StrategyAction = Measurement | Literal["PASS"]
type PayoffVector = tuple[float, float]


@dataclass(frozen=True)
class ExtensiveFormSolution:
    """Optimal action correspondence and values for a full game graph.

    Information-state keys are ``(belief_index, depth)``, where
    ``belief_index`` is the 0-based position in the graph's
    ``belief_states`` enumeration.
    """

    root_state: InformationState
    values: dict[InformationState, PayoffVector]
    policy: dict[InformationState, tuple[StrategyAction, ...]]
    genes: dict[InformationState, tuple[int, ...]]
    policy_classes: dict[tuple[int, tuple[int, ...]], tuple[InformationState, ...]]
    tie_counts: dict[InformationState, int]


def _partition(
    belief: BeliefState,
    measurement: Measurement,
) -> dict[int, BeliefState]:
    """Partition a belief by measurement outcome."""
    groups: dict[int, list[Type]] = {}
    for scenario in belief:
        groups.setdefault(get_outcome(measurement, scenario), []).append(scenario)
    return {outcome: tuple(group) for outcome, group in groups.items()}


def _solve_strategy_compact(
    tree: nx.DiGraph,
    *,
    mode: PayoffMode,
    tolerance: float,
    include_ties: bool,
) -> ExtensiveFormSolution:
    """Solve a lazy game specification with one abstract PASS action."""
    measurements: tuple[Measurement, ...] = tree.graph["measurements"]
    beliefs: tuple[BeliefState, ...] = tree.graph["belief_states"]
    initial_belief: BeliefState = tree.nodes[tree.graph["root"]]["belief_state"]
    belief_index = {belief: index for index, belief in enumerate(beliefs)}
    measure_index = {
        measurement: index + 1 for index, measurement in enumerate(measurements)
    }

    action_data: dict[
        int,
        tuple[tuple[tuple[Measurement, ...], ...], np.ndarray, np.ndarray, np.ndarray],
    ] = {}
    max_depth: dict[int, int] = {}
    for belief_id, belief in enumerate(beliefs):
        partitions: dict[tuple[BeliefState, ...], list[Measurement]] = {}
        for measurement in measurements:
            outcome_groups = _partition(belief, measurement)
            if len(outcome_groups) > 1:
                partition = tuple(sorted(outcome_groups.values()))
                partitions.setdefault(partition, []).append(measurement)

        action_classes = sorted(
            partitions.items(),
            key=lambda item: measure_index[item[1][0]],
        )
        children: list[list[int]] = []
        probability_rows: list[list[float]] = []
        reward_rows: list[list[float]] = []
        for partition, _equivalent_measurements in action_classes:
            outcome_child_ids: list[int] = []
            child_probabilities: list[float] = []
            child_rewards: list[float] = []
            for posterior in partition:
                outcome_child_ids.append(belief_index[posterior])
                child_probabilities.append(len(posterior) / len(belief))
                child_rewards.append(
                    payoff(
                        posterior,
                        len(posterior) == 1,
                        prior_belief=belief,
                        initial_belief=initial_belief,
                        mode=mode,
                    ),
                )
            padding = 3 - len(outcome_child_ids)
            children.append(outcome_child_ids + [-1] * padding)
            child_probabilities.extend([0.0] * padding)
            child_rewards.extend([0.0] * padding)
            probability_rows.append(child_probabilities)
            reward_rows.append(child_rewards)
        action_data[belief_id] = (
            tuple(tuple(action) for _, action in action_classes),
            np.asarray(children, dtype=np.int32).reshape((-1, 3)),
            np.asarray(probability_rows, dtype=np.float64).reshape((-1, 3)),
            np.asarray(reward_rows, dtype=np.float64).reshape((-1, 3)),
        )
        max_depth[belief_id] = len(measurements) - sum(
            len(action) for _, action in action_classes
        )

    min_depth = {belief_index[initial_belief]: 0}
    for belief_id, belief in sorted(
        enumerate(beliefs),
        key=lambda item: len(item[1]),
        reverse=True,
    ):
        if belief_id not in min_depth or len(belief) == 1:
            continue
        _actions, child_indices, _, _ = action_data[belief_id]
        for child_id in child_indices.ravel():
            if child_id < 0:
                continue
            child_id = int(child_id)
            next_depth = min_depth[belief_id] + 1
            min_depth[child_id] = min(min_depth.get(child_id, next_depth), next_depth)

    max_states_depth = max(max_depth.values(), default=0)
    values_array = np.zeros((len(beliefs), max_states_depth + 2, 2), dtype=np.float64)
    values: dict[InformationState, PayoffVector] = {}
    policy: dict[InformationState, tuple[StrategyAction, ...]] = {}
    genes: dict[InformationState, tuple[int, ...]] = {}
    tie_counts: dict[InformationState, int] = {}
    policy_group_map: dict[tuple[int, tuple[int, ...]], list[InformationState]] = {}

    for belief_id, belief in sorted(enumerate(beliefs), key=lambda item: len(item[1])):
        if belief_id not in min_depth:
            continue
        actions, child_indices, probabilities, rewards = action_data[belief_id]
        if len(belief) == 1 or not actions:
            state = (belief_id, min_depth[belief_id])
            values[state] = (0.0, 0.0)
            policy[state] = ()
            genes[state] = ()
            tie_counts[state] = 0
            continue

        for depth in range(max_depth[belief_id], min_depth[belief_id] - 1, -1):
            mover = depth % 2
            child_values = values_array[child_indices, depth + 1, :]
            expected_reward = (probabilities * rewards).sum(axis=1)
            expected_continuation = (probabilities[:, :, None] * child_values).sum(
                axis=1,
            )
            action_vectors = expected_continuation.copy()
            action_vectors[:, mover] += expected_reward
            pass_vector = values_array[belief_id, depth + 1, :].copy()
            pass_vector[mover] += payoff(
                belief,
                False,
                prior_belief=belief,
                initial_belief=initial_belief,
                mode=mode,
            )
            best = float(action_vectors[:, mover].max())
            if depth < max_depth[belief_id] and pass_vector[mover] > best:
                best = float(pass_vector[mover])
            selected = np.flatnonzero(best - action_vectors[:, mover] <= tolerance)
            tied_measurements = sorted(
                (
                    measurement
                    for index in selected
                    for measurement in actions[int(index)]
                ),
                key=measure_index.__getitem__,
            )
            pass_is_tied = (
                depth < max_depth[belief_id] and best - pass_vector[mover] <= tolerance
            )
            chosen_actions: list[StrategyAction] = [*tied_measurements]
            if pass_is_tied:
                chosen_actions.append("PASS")
            canonical: StrategyAction = (
                tied_measurements[0] if tied_measurements else "PASS"
            )
            chosen_vector = (
                pass_vector if canonical == "PASS" else action_vectors[int(selected[0])]
            )
            values_array[belief_id, depth] = chosen_vector
            state = (belief_id, depth)
            returned_actions = chosen_actions if include_ties else [canonical]
            encoded = tuple(
                0 if action == "PASS" else measure_index[action]
                for action in returned_actions
            )
            policy[state] = tuple(returned_actions)
            genes[state] = encoded
            tie_counts[state] = len(tied_measurements) + int(pass_is_tied)
            values[state] = (float(chosen_vector[0]), float(chosen_vector[1]))
            policy_group_map.setdefault((mover, encoded), []).append(state)

    root_state = (belief_index[initial_belief], 0)
    return ExtensiveFormSolution(
        root_state=root_state,
        values=values,
        policy=policy,
        genes=genes,
        policy_classes={key: tuple(states) for key, states in policy_group_map.items()},
        tie_counts=tie_counts,
    )


def solve_extensive_form(
    tree: nx.DiGraph,
    *,
    tolerance: float = 1e-12,
    include_ties: bool = True,
) -> ExtensiveFormSolution:
    """Solve a full extensive form by backward induction.

    The mover at depth d is player d % 2. The mover maximizes their own
    cumulative payoff; ties are returned in the policy correspondence.

    Call ``game_theory.assign_payoffs`` before solving. The solver reads the
    current edge ``reward`` attributes, so assigning a different mode and
    solving again reuses the same graph. Policy keys are ``(belief_index,
    depth)``, where ``belief_index`` is the 0-based position in
    ``tree.graph["belief_states"]``. Physical pass measurements are encoded
    as 0 in ``genes``; split
    measurements use their 1-based index in ``tree.graph["measurements"]``.
    """
    if tree.graph.get("model") != "balance-puzzle Bayesian game graph":
        msg = "tree must be a full Bayesian game graph from build_extensive_form"
        raise ValueError(msg)
    if tolerance < 0:
        msg = "tolerance must be non-negative"
        raise ValueError(msg)

    if "payoff_mode" not in tree.graph:
        msg = "call assign_payoffs(tree, mode=...) before solving"
        raise ValueError(msg)
    payoff_mode: PayoffMode = tree.graph["payoff_mode"]
    if tree.graph.get("strategy_compact"):
        return _solve_strategy_compact(
            tree,
            mode=payoff_mode,
            tolerance=tolerance,
            include_ties=include_ties,
        )

    measurements: tuple[Measurement, ...] = tree.graph["measurements"]
    belief_index = {
        belief: index for index, belief in enumerate(tree.graph["belief_states"])
    }
    measurement_index = {
        measurement: index for index, measurement in enumerate(measurements, 1)
    }

    branches: dict[int, dict[Measurement, dict[int, tuple[int, float]]]] = {
        node: {} for node in tree
    }
    for source, target, data in tree.edges(data=True):
        if "reward" not in data:
            msg = "tree has no edge rewards; call assign_payoffs(tree, mode=...) first"
            raise ValueError(msg)
        edge_measurements = data["measurement"]
        if not isinstance(edge_measurements, list):
            edge_measurements = [edge_measurements]
        outcomes = data["outcome"]
        if not isinstance(outcomes, list):
            outcomes = [outcomes]
        for measurement, outcome in zip(edge_measurements, outcomes, strict=True):
            branches[source].setdefault(measurement, {})[outcome] = (
                target,
                float(data["reward"]),
            )

    node_values: dict[int, PayoffVector] = {}
    node_policy: dict[int, tuple[StrategyAction, ...]] = {}
    node_tie_counts: dict[int, int] = {}

    for node in reversed(list(nx.topological_sort(tree))):
        attrs = tree.nodes[node]
        belief: BeliefState = attrs["belief_state"]
        depth: int = attrs["depth"]
        mover = depth % 2

        if len(belief) == 1:
            node_values[node] = (0.0, 0.0)
            node_policy[node] = ()
            node_tie_counts[node] = 0
            continue

        informative: dict[Measurement, dict[int, tuple[int, float]]] = {}
        pass_targets: list[tuple[int, float]] = []
        for measurement, outcomes in branches[node].items():
            target_beliefs = {
                tree.nodes[target]["belief_state"] for target, _ in outcomes.values()
            }
            if target_beliefs == {belief}:
                pass_targets.extend(outcomes.values())
            else:
                informative[measurement] = outcomes

        if not informative:
            node_values[node] = (0.0, 0.0)
            node_policy[node] = ()
            node_tie_counts[node] = 0
            continue

        action_values: dict[StrategyAction, PayoffVector] = {}
        for measurement, outcomes in informative.items():
            own = other = 0.0
            for target, reward in outcomes.values():
                posterior: BeliefState = tree.nodes[target]["belief_state"]
                probability = len(posterior) / len(belief)
                continuation = node_values[target]
                own += probability * (reward + continuation[mover])
                other += probability * continuation[1 - mover]
            action_values[measurement] = (own, other) if mover == 0 else (other, own)

        if pass_targets:
            target, reward = pass_targets[0]
            pass_value = list(node_values[target])
            pass_value[mover] += reward
            action_values["PASS"] = (pass_value[0], pass_value[1])

        best = max(value[mover] for value in action_values.values())
        optimal = tuple(
            action
            for action in [*measurements, "PASS"]
            if action in action_values
            and best - action_values[action][mover] <= tolerance
        )
        node_values[node] = action_values[optimal[0]]
        node_policy[node] = optimal if include_ties else optimal[:1]
        node_tie_counts[node] = len(optimal)

    policy: dict[InformationState, tuple[StrategyAction, ...]] = {}
    values: dict[InformationState, PayoffVector] = {}
    genes: dict[InformationState, tuple[int, ...]] = {}
    groups: dict[tuple[int, tuple[int, ...]], list[InformationState]] = {}
    tie_counts: dict[InformationState, int] = {}
    for node, attrs in tree.nodes(data=True):
        state = (belief_index[attrs["belief_state"]], attrs["depth"])
        actions = node_policy[node]
        gene = tuple(
            0 if action == "PASS" else measurement_index[action] for action in actions
        )
        policy[state] = actions
        values[state] = node_values[node]
        genes[state] = gene
        tie_counts[state] = node_tie_counts[node]
        if actions:
            groups.setdefault((attrs["depth"] % 2, gene), []).append(state)

    root_attrs = tree.nodes[tree.graph["root"]]
    root_state = (
        belief_index[root_attrs["belief_state"]],
        root_attrs["depth"],
    )
    return ExtensiveFormSolution(
        root_state=root_state,
        values=values,
        policy=policy,
        genes=genes,
        policy_classes={key: tuple(states) for key, states in groups.items()},
        tie_counts=tie_counts,
    )
