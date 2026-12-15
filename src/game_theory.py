"""Type-specific extensive forms for the balance-puzzle Bayesian game."""

from collections import deque
from collections.abc import Sequence
from typing import Literal

import networkx as nx

from balance_puzzle import (
    BeliefState,
    Coin,
    CounterfeitType,
    Measurement,
    Type,
    entropy,
    get_outcome,
    possible_belief_states,
    possible_measurements,
)

type PayoffMode = Literal["identification", "information_gain", "cumulative_ratio"]

__all__ = ["assign_payoffs", "build_extensive_form", "payoff"]


def build_extensive_form(
    counterfeit_type: CounterfeitType | int,
    coins: Sequence[Coin],
    *,
    mode: PayoffMode = "identification",
) -> nx.DiGraph:
    """Build a measurement tree or full game graph for the balance puzzle.

    If ``counterfeit_type`` is an integer, builds the full Bayesian game graph
    for that many counterfeits. If ``counterfeit_type`` is a string or iterable
    of coin labels, builds the type-specific extensive form for that scenario;
    its only successor per measurement is the outcome group containing the
    true type.

    Nodes are merged by ``(belief_state, depth)`` (depth = number of
    measurements made), so a belief reached at different depths stays
    distinct -- the player to move is still determined by depth. A merged
    node records every history reaching it in ``sequences`` /
    ``used_measurement_sets``; ``sequence`` / ``used_measurements`` are the
    first such history. A measurement is offered from a merged node iff it
    is unused in at least one of its histories; this includes
    non-splitting measurements, which move to the same belief at the next
    depth (a pass). Measurements already used in a history cannot split
    the belief reached by that history, but may still be offered if
    another history reaching the node has not used them.

    Args:
        counterfeit_type: Number of counterfeit coins (int) or the counterfeit
            coin(s) as a string/iterable.
        coins: All coin labels.
        mode: Payoff scheme for full game graph (ignored for type-specific
            trees; call ``assign_payoffs`` there).

    Returns:
        A directed acyclic graph. Node attributes include ``belief_state``,
        ``sequence``, ``sequences``, ``used_measurements``,
        ``used_measurement_sets``, ``depth``, ``identified``, and
        ``converged``; full-graph nodes also carry ``payoff`` (from the
        first parent reaching them; the per-edge ``reward`` is exact).
        Edge attributes include ``measurement`` and ``outcome`` -- lists for
        type-specific trees, and for the full graph a scalar unless several
        measurements from the same parent reach the same child, in which
        case parallel lists. Full-graph edges also carry ``probability``
        and ``reward``.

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
    initial_belief = max(belief_states, key=len)
    if true_type is not None and true_type not in initial_belief:
        msg = f"counterfeit type {true_type!r} is not a valid coin subset"
        raise ValueError(msg)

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
        belief_states=tuple(sorted(belief_states, key=lambda s: (len(s), s))),
        root=0,
    )
    if true_type is None:
        tree.graph["mode"] = mode

    def add_node(
        belief: BeliefState,
        depth_: int,
        sequences: list[tuple[Measurement, ...]],
        node_payoff: float,
    ) -> int:
        node = tree.number_of_nodes()
        attrs: dict = {
            "belief_state": belief,
            "sequence": sequences[0],
            "sequences": list(sequences),
            "used_measurements": frozenset(sequences[0]),
            "used_measurement_sets": [frozenset(seq) for seq in sequences],
            "depth": depth_,
            "identified": len(belief) == 1,
            "converged": False,
        }
        if true_type is None:
            attrs["payoff"] = node_payoff
        tree.add_node(node, **attrs)
        node_id[(belief, depth_)] = node
        return node

    node_id: dict[tuple[BeliefState, int], int] = {}
    add_node(initial_belief, 0, [()], 0.0)

    # Breadth-first by depth: every parent (depth - 1) is expanded before a
    # node at `depth`, so its history lists are complete when it expands.
    pending: deque[int] = deque([0])
    while pending:
        node = pending.popleft()
        belief = tree.nodes[node]["belief_state"]
        depth = tree.nodes[node]["depth"]
        if len(belief) == 1:
            continue

        # Measurements used in every history reaching this node.
        common_used = set.intersection(
            *(set(s) for s in tree.nodes[node]["used_measurement_sets"]),
        )
        transitions: list[tuple[Measurement, int, BeliefState]] = []
        for measurement in available:
            if measurement in common_used:
                continue
            groups = _partition(belief, measurement)
            if true_type is None:
                # Every outcome group, including the single group of a
                # non-splitting measurement (a pass to the same belief at
                # depth + 1); dropping it would remove legal trajectories.
                transitions.extend(
                    (measurement, outcome, posterior)
                    for outcome, posterior in groups.items()
                )
            else:
                outcome = get_outcome(measurement, true_type)
                transitions.append((measurement, outcome, groups[outcome]))

        if not any(posterior != belief for _, _, posterior in transitions):
            tree.nodes[node]["converged"] = True
            continue

        for measurement, outcome, posterior in transitions:
            new_sequences: list[tuple[Measurement, ...]] = [
                (*seq, measurement)
                for seq in tree.nodes[node]["sequences"]
                if measurement not in seq
            ]
            if not new_sequences:
                continue
            reward = (
                payoff(
                    posterior,
                    len(posterior) == 1,
                    prior_belief=belief,
                    initial_belief=initial_belief,
                    mode=mode,
                )
                if true_type is None
                else 0.0
            )
            child_key = (posterior, depth + 1)
            if child_key in node_id:
                child = node_id[child_key]
                tree.nodes[child]["sequences"].extend(new_sequences)
                tree.nodes[child]["used_measurement_sets"].extend(
                    frozenset(seq) for seq in new_sequences
                )
            else:
                child = add_node(posterior, depth + 1, new_sequences, reward)
                pending.append(child)

            if tree.has_edge(node, child):
                data = tree.edges[node, child]
                if true_type is None and not isinstance(data["measurement"], list):
                    data["measurement"] = [data["measurement"]]
                    data["outcome"] = [data["outcome"]]
                data["measurement"].append(measurement)
                data["outcome"].append(outcome)
            else:
                edge: dict = {
                    "measurement": [measurement]
                    if true_type is not None
                    else measurement,
                    "outcome": [outcome] if true_type is not None else outcome,
                }
                if true_type is None:
                    edge.update(
                        probability=len(posterior) / len(belief),
                        reward=reward,
                    )
                tree.add_edge(node, child, **edge)

    return tree


def assign_payoffs(tree: nx.DiGraph, *, mode: PayoffMode = "identification") -> None:
    """Assign or update the ``payoff`` attribute on every node of the tree in-place.

    Args:
        tree: A type-specific extensive form produced by ``build_extensive_form``.
        mode: Payoff scheme to use.

    """
    root = tree.graph["root"]
    initial_belief = tree.nodes[root]["belief_state"]
    for node in tree.nodes:
        attrs = tree.nodes[node]
        parents = list(tree.predecessors(node))
        prior_belief = (
            tree.nodes[parents[0]]["belief_state"] if parents else initial_belief
        )
        attrs["payoff"] = payoff(
            attrs["belief_state"],
            attrs["identified"],
            prior_belief=prior_belief,
            initial_belief=initial_belief,
            mode=mode,
        )


def _partition(
    belief: BeliefState,
    measurement: Measurement,
) -> dict[int, BeliefState]:
    """Group a belief state's scenarios by measurement outcome.

    Groups keep the belief's (sorted) scenario order.
    """
    groups: dict[int, list[Type]] = {}
    for scenario in belief:
        groups.setdefault(get_outcome(measurement, scenario), []).append(scenario)
    return {outcome: tuple(group) for outcome, group in groups.items()}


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
            ``information_gain``).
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

    # cumulative_ratio
    if initial_belief is None:
        msg = "initial_belief is required for cumulative_ratio payoff"
        raise ValueError(msg)
    initial_entropy = entropy(initial_belief)
    if initial_entropy == 0.0:
        return 1.0
    return (initial_entropy - entropy(belief_state)) / initial_entropy
