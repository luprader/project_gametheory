"""Type-specific extensive forms for the balance-puzzle Bayesian game."""

from collections import deque
from collections.abc import Sequence
from itertools import combinations
from math import log2
from typing import Literal

import networkx as nx

from balance_puzzle import (
    BeliefState,
    Coin,
    CounterfeitType,
    Type,
    _outcome_table,
    entropy,
    possible_belief_states,
    possible_measurements,
)

type PayoffMode = Literal["identification", "information_gain", "cumulative_ratio"]

__all__ = [
    "assign_payoffs",
    "build_extensive_form",
    "payoff",
    "solve_extensive_form",
]


def build_extensive_form(
    counterfeit_type: CounterfeitType | int,
    coins: Sequence[Coin],
) -> nx.DiGraph:
    """Build a measurement tree or full game graph for the balance puzzle.

    If ``counterfeit_type`` is an integer, builds the full Bayesian game graph
    for that many counterfeits. If ``counterfeit_type`` is a string or iterable
    of coin labels, builds the type-specific extensive form for that scenario;
    its only successor per measurement is the outcome group containing the
    true type.

    Nodes are merged by ``(belief_state, depth)`` (depth = number of
    measurements made), so a belief reached at different depths stays
    distinct -- the player to move is still determined by depth. No histories
    are stored: measurements splitting the belief are unused in every
    history reaching the node, and the count of unused non-splitting
    measurements is ``len(available) - depth - (#splitting)``, so pass edges
    (non-splitting measurements, labelled with all of them) exist iff that
    count is positive.

    Args:
        counterfeit_type: Number of counterfeit coins (int) or the counterfeit
            coin(s) as a string/iterable.
        coins: All coin labels.

    Returns:
        A DAG without payoff values. Its nodes include belief,
        depth, identification, and convergence attributes; full-game edges
        also carry transition probabilities. Call ``assign_payoffs`` to add
        or update node payoffs and edge rewards.

    """
    labels = tuple(sorted(coins))
    available = possible_measurements(labels)

    # Resolve the two call shapes to (true type or None, counterfeit count).
    if isinstance(counterfeit_type, int):
        true_type: Type | None = None
        counterfeit_count = counterfeit_type
        if not 1 <= counterfeit_count <= len(labels):
            raise ValueError("counterfeit_count must be between 1 and number of coins")
    else:
        true_type = (
            (counterfeit_type,)
            if isinstance(counterfeit_type, str)
            else tuple(sorted(set(counterfeit_type)))
        )
        if not true_type:
            msg = "a counterfeit type must contain at least one coin"
            raise ValueError(msg)
        counterfeit_count = len(true_type)

    belief_states = possible_belief_states(labels, counterfeit_count)
    scenarios = tuple(combinations(labels, counterfeit_count))
    scenario_index = {scenario: i for i, scenario in enumerate(scenarios)}
    if true_type is not None and true_type not in scenario_index:
        msg = f"counterfeit type {true_type!r} is not a valid coin subset"
        raise ValueError(msg)
    idx_beliefs = [tuple(scenario_index[s] for s in belief) for belief in belief_states]
    belief_id = {belief: i for i, belief in enumerate(idx_beliefs)}
    outcomes = _outcome_table(labels, scenarios, available)
    true_idx = scenario_index[true_type] if true_type is not None else None
    initial_idx = tuple(range(len(scenarios)))

    part_cache: dict[
        tuple[tuple[int, ...], int],
        tuple[tuple[int, tuple[int, ...]], ...],
    ] = {}

    def partition(
        belief: tuple[int, ...],
        m_index: int,
    ) -> tuple[tuple[int, tuple[int, ...]], ...]:
        key = (belief, m_index)
        cached = part_cache.get(key)
        if cached is None:
            groups: dict[int, list[int]] = {}
            row = outcomes[m_index]
            for s in belief:
                groups.setdefault(row[s], []).append(s)
            cached = tuple((o, tuple(g)) for o, g in groups.items())
            part_cache[key] = cached
        return cached

    # Internal arrays, converted to a DiGraph once at the end. Node ids are
    # assigned breadth-first, so ids increase with depth (children > parents).
    #
    # No histories are tracked: a measurement that splits the current belief
    # cannot have been used before (its outcome would already be fixed), so
    # every splitting measurement is available at every history reaching
    # (belief, depth), and the number of unused non-splitting measurements
    # left is exactly len(available) - depth - (#splitting measurements).
    # Pass edges therefore exist iff that count is positive; their labels
    # list every non-splitting measurement (the specific ones available
    # depend on the history, but all lead to the same child node).
    node_belief: list[tuple[int, ...]] = [initial_idx]
    node_depth: list[int] = [0]
    converged: list[bool] = [False]
    node_id: dict[tuple[tuple[int, ...], int], int] = {(initial_idx, 0): 0}
    # (source, target) -> [measurement indices, outcomes, probability]
    edges: dict[tuple[int, int], list] = {}

    pending: deque[int] = deque([0])
    while pending:
        node = pending.popleft()
        belief = node_belief[node]
        depth = node_depth[node]
        if len(belief) == 1:
            continue

        groups_by_measurement = [
            partition(belief, m_index) for m_index in range(len(available))
        ]
        splitting = sum(len(groups) > 1 for groups in groups_by_measurement)
        if splitting == 0:
            converged[node] = True
            continue
        passes_left = len(available) - depth - splitting

        transitions: list[tuple[int, int, tuple[int, ...]]] = []
        for m_index, groups in enumerate(groups_by_measurement):
            if len(groups) == 1 and passes_left <= 0:
                continue  # non-splitting measurement, but none left unused
            if true_type is None:
                # Every outcome group, including the single group of a
                # non-splitting measurement (a pass to the same belief at
                # depth + 1); dropping it would remove legal trajectories.
                transitions.extend(
                    (m_index, outcome, posterior) for outcome, posterior in groups
                )
            else:
                assert true_idx is not None
                outcome = outcomes[m_index][true_idx]
                posterior = next(p for o, p in groups if o == outcome)
                transitions.append((m_index, outcome, posterior))

        for m_index, outcome, posterior in transitions:
            child_key = (posterior, depth + 1)
            child = node_id.get(child_key)
            if child is None:
                child = len(node_belief)
                node_id[child_key] = child
                node_belief.append(posterior)
                node_depth.append(depth + 1)
                converged.append(False)
                pending.append(child)

            edge = edges.get((node, child))
            if edge is None:
                probability = (
                    len(posterior) / len(belief) if true_type is None else None
                )
                edges[(node, child)] = [[m_index], [outcome], probability]
            else:
                edge[0].append(m_index)
                edge[1].append(outcome)

    tree = nx.DiGraph(
        model=(
            "balance-puzzle Bayesian game graph"
            if true_type is None
            else "type-specific balance-puzzle extensive form"
        ),
    )
    tree.graph.update(
        counterfeit_type=true_type,
        counterfeit_count=counterfeit_count,
        measurements=available,
        belief_states=belief_states,
        root=0,
    )
    for node in range(len(node_belief)):
        bid = belief_id[node_belief[node]]
        tree.add_node(
            node,
            belief_state=belief_states[bid],
            belief_index=bid,
            depth=node_depth[node],
            identified=len(node_belief[node]) == 1,
            converged=converged[node],
        )
    for (source, target), (m_indices, edge_outcomes, probability) in edges.items():
        meas = [available[i] for i in m_indices]
        if true_type is None:
            tree.add_edge(
                source,
                target,
                measurement=meas[0] if len(meas) == 1 else meas,
                outcome=edge_outcomes[0] if len(meas) == 1 else edge_outcomes,
                probability=probability,
                measurement_indices=m_indices[0] if len(meas) == 1 else m_indices,
            )
        else:
            tree.add_edge(
                source,
                target,
                measurement=meas,
                outcome=edge_outcomes,
                measurement_indices=m_indices,
            )
    return tree


def assign_payoffs(tree: nx.DiGraph, *, mode: PayoffMode = "identification") -> None:
    """Assign or update node payoffs and transition rewards in-place.

    Args:
        tree: Any extensive form produced by ``build_extensive_form``.
        mode: Payoff scheme to use.

    """
    root = tree.graph["root"]
    initial_belief = tree.nodes[root]["belief_state"]
    tree.graph["payoff_mode"] = mode
    entropy_by_size: dict[int, float] = {}

    def entropy_of(belief: BeliefState) -> float:
        size = len(belief)
        value = entropy_by_size.get(size)
        if value is None:
            value = log2(size) if size > 1 else 0.0
            entropy_by_size[size] = value
        return value

    initial_entropy = entropy_of(initial_belief)

    def value(prior: BeliefState, belief: BeliefState, identified: bool) -> float:
        if mode == "identification":
            return 1.0 if identified else 0.0
        drop = entropy_of(prior) - entropy_of(belief)
        if mode == "information_gain":
            return drop
        return drop / initial_entropy if initial_entropy else 0.0

    for node in tree.nodes:
        attrs = tree.nodes[node]
        parent = next(tree.predecessors(node), None)
        prior_belief = (
            tree.nodes[parent]["belief_state"] if parent is not None else initial_belief
        )
        attrs["payoff"] = value(
            prior_belief,
            attrs["belief_state"],
            attrs["identified"],
        )

    for source, target, attrs in tree.edges(data=True):
        attrs["reward"] = value(
            tree.nodes[source]["belief_state"],
            tree.nodes[target]["belief_state"],
            tree.nodes[target]["identified"],
        )


def payoff(
    belief_state: BeliefState,
    identified: bool,
    *,
    prior_belief: BeliefState | None = None,
    initial_belief: BeliefState | None = None,
    mode: PayoffMode = "identification",
) -> float:
    """Return the payoff for reaching this belief state.

    Args:
        belief_state: The posterior belief state after the measurement.
        identified: Whether the counterfeit is uniquely identified.
        prior_belief: Belief state before the measurement (required for
            ``information_gain`` and ``cumulative_ratio``).
        initial_belief: Belief state at the root of the tree (required for
            ``cumulative_ratio``).
        mode: Payoff scheme to use.

    Raises:
        ValueError: If a required belief state argument is missing.

    """
    if mode == "identification":
        return 1.0 if identified else 0.0

    if mode == "information_gain":
        if prior_belief is None:
            msg = "prior_belief is required for information_gain payoff"
            raise ValueError(msg)
        return entropy(prior_belief) - entropy(belief_state)

    # cumulative_ratio: this move's entropy drop as a fraction of the
    # root entropy. Summing a player's move rewards therefore gives the
    # fraction of the initial information supplied by that player.
    if prior_belief is None:
        msg = "prior_belief is required for cumulative_ratio payoff"
        raise ValueError(msg)
    if initial_belief is None:
        msg = "initial_belief is required for cumulative_ratio payoff"
        raise ValueError(msg)
    initial_entropy = entropy(initial_belief)
    if initial_entropy == 0.0:
        return 0.0
    return (entropy(prior_belief) - entropy(belief_state)) / initial_entropy


def solve_extensive_form(
    tree: nx.DiGraph,
) -> tuple[
    dict[tuple[int, int], tuple[float, float]],
    dict[tuple[int, int], tuple[int, ...]],
]:
    """Solve by backward induction and return ``(values, policy)``.

    Call ``assign_payoffs`` first. States are ``(belief_index, depth)``;
    policy values are tied 0-based measurement indices. Every measurement
    leaving a node is a legal move, including ones that do not split the
    belief (they move to the same belief at the next depth).
    """
    if tree.graph.get("model") != "balance-puzzle Bayesian game graph":
        raise ValueError("tree must be a full Bayesian game graph")

    nodes = list(tree)
    position = {node: i for i, node in enumerate(nodes)}
    sizes: list[int] = []
    belief_indices: list[int] = []
    depths: list[int] = []
    belief_id: dict[tuple, int] | None = None
    for node in nodes:
        attrs = tree.nodes[node]
        sizes.append(len(attrs["belief_state"]))
        depths.append(attrs["depth"])
        if "belief_index" in attrs:
            belief_indices.append(attrs["belief_index"])
        else:
            if belief_id is None:
                belief_id = {
                    belief: i for i, belief in enumerate(tree.graph["belief_states"])
                }
            belief_indices.append(belief_id[attrs["belief_state"]])

    measurement_id: dict[tuple, int] | None = None

    # branches[p][measurement_index] = [(child_position, probability, reward)]
    branches: list[dict[int, list[tuple[int, float, float]]]] = [{} for _ in nodes]
    for source, target, data in tree.edges(data=True):
        raw_indices = data.get("measurement_indices")
        if raw_indices is None:
            meas = data["measurement"]
            if measurement_id is None:
                measurement_id = {
                    m: i for i, m in enumerate(tree.graph["measurements"])
                }
            indices = (
                (measurement_id[meas],)
                if not isinstance(meas, list)
                else tuple(measurement_id[m] for m in meas)
            )
        elif isinstance(raw_indices, int):
            indices = (raw_indices,)
        else:
            indices = tuple(raw_indices)
        probability = data.get("probability")
        if probability is None:
            probability = sizes[position[target]] / sizes[position[source]]
        reward = float(data["reward"])
        for index in indices:
            branches[position[source]].setdefault(index, []).append(
                (position[target], probability, reward),
            )

    # Builder assigns node ids breadth-first, so reversed id order is a
    # reverse topological order (every edge goes parent id < child id).
    node_values: list[tuple[float, float]] = [(0.0, 0.0)] * len(nodes)
    values: dict[tuple[int, int], tuple[float, float]] = {}
    policy: dict[tuple[int, int], tuple[int, ...]] = {}
    for p in range(len(nodes) - 1, -1, -1):
        mover = depths[p] % 2
        best: float | None = None
        best_value = (0.0, 0.0)
        best_actions: list[int] = []
        # Measurements inducing the same branches share one evaluation.
        evaluated: dict[tuple[tuple[int, float, float], ...], tuple[float, float]] = {}
        for index, items in branches[p].items():
            signature = tuple(items)
            value = evaluated.get(signature)
            if value is None:
                own = other = 0.0
                for child, prob, reward in items:
                    continuation = node_values[child]
                    own += prob * (reward + continuation[mover])
                    other += prob * continuation[1 - mover]
                value = (own, other) if mover == 0 else (other, own)
                evaluated[signature] = value
            if best is None or value[mover] > best + 1e-12:
                best = value[mover]
                best_value = value
                best_actions = [index]
            elif value[mover] >= best - 1e-12:
                best_actions.append(index)
        node_values[p] = best_value
        key = (belief_indices[p], depths[p])
        values[key] = best_value
        policy[key] = tuple(sorted(best_actions))
    return values, policy
