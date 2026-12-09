"""Type-specific extensive forms for the balance-puzzle Bayesian game."""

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
    (information states: belief + used measurements) for that many counterfeits.
    If ``counterfeit_type`` is a string or iterable of coin labels, builds the
    type-specific extensive form for that scenario.

    Args:
        counterfeit_type: Number of counterfeit coins (int) or the counterfeit
            coin(s) as a string/iterable.
        coins: All coin labels.
        mode: Payoff scheme for full game graph (ignored for type-specific trees).

    Returns:
        A directed acyclic graph. Node attributes include ``belief_state``,
        ``used_measurements``, ``depth``, ``identified``, ``converged``,
        and ``payoff`` (0 for root). Edge attributes include ``measurement``,
        ``outcome``, ``probability``, and ``reward``.
        For type-specific trees, terminal siblings are merged and edges store
        ``measurement``/``outcome`` as lists; ``sequences`` and
        ``used_measurement_sets`` node attributes record all histories.

    """
    labels = tuple(sorted(coins))
    available = possible_measurements(labels)

    # Full game graph (int = counterfeit count)
    if isinstance(counterfeit_type, int):
        counterfeit_count = counterfeit_type
        if not 1 <= counterfeit_count <= len(labels):
            raise ValueError("counterfeit_count must be between 1 and number of coins")

        belief_states = possible_belief_states(labels, counterfeit_count)
        initial_belief = max(belief_states, key=len)

        tree = nx.DiGraph(model="balance-puzzle Bayesian game graph")
        tree.graph.update(
            counterfeit_type=None,
            counterfeit_count=counterfeit_count,
            measurements=available,
            belief_states=tuple(sorted(belief_states, key=lambda s: (len(s), s))),
            mode=mode,
            root=0,
        )
        tree.add_node(
            0,
            belief_state=initial_belief,
            used_measurements=frozenset(),
            depth=0,
            identified=len(initial_belief) == 1,
            converged=False,
            payoff=0.0,
        )

        pending = [0]
        while pending:
            node = pending.pop()
            belief = tree.nodes[node]["belief_state"]
            used = tree.nodes[node]["used_measurements"]
            if len(belief) == 1:
                continue

            for measurement in available:
                if measurement in used:
                    continue
                groups: dict[int, list[Type]] = {}
                for scenario in belief:
                    groups.setdefault(get_outcome(measurement, scenario), []).append(
                        scenario,
                    )
                if len(groups) <= 1:
                    continue
                for outcome, scenarios in groups.items():
                    posterior = tuple(sorted(scenarios, key=lambda s: tuple(sorted(s))))
                    child_used = used | {measurement}
                    child = tree.number_of_nodes()
                    reward = payoff(
                        posterior,
                        len(posterior) == 1,
                        prior_belief=belief,
                        initial_belief=initial_belief,
                        mode=mode,
                    )
                    tree.add_node(
                        child,
                        belief_state=posterior,
                        used_measurements=child_used,
                        depth=len(child_used),
                        identified=len(posterior) == 1,
                        converged=False,
                        payoff=reward,
                    )
                    tree.add_edge(
                        node,
                        child,
                        measurement=measurement,
                        outcome=outcome,
                        probability=len(posterior) / len(belief),
                        reward=reward,
                    )
                    pending.append(child)
        return tree

    # Type-specific tree (original behavior)
    counterfeit_coins: Type = (
        (counterfeit_type,)
        if isinstance(counterfeit_type, str)
        else tuple(sorted(set(counterfeit_type)))
    )
    if not counterfeit_coins:
        msg = "a counterfeit type must contain at least one coin"
        raise ValueError(msg)

    belief_states = possible_belief_states(coins, len(counterfeit_coins))
    initial_belief = max(belief_states, key=len)
    if counterfeit_coins not in initial_belief:
        msg = f"counterfeit type {counterfeit_coins!r} is not a valid coin subset"
        raise ValueError(msg)

    tree = nx.DiGraph(model="type-specific balance-puzzle extensive form")
    tree.graph["counterfeit_type"] = counterfeit_coins
    tree.graph["counterfeit_count"] = len(counterfeit_coins)
    tree.graph["measurements"] = available
    tree.graph["belief_states"] = tuple(
        sorted(
            belief_states,
            key=lambda state: (
                len(state),
                tuple(sorted(tuple(sorted(scenario)) for scenario in state)),
            ),
        ),
    )
    tree.graph["root"] = 0
    root_identified = len(initial_belief) == 1
    tree.add_node(
        0,
        belief_state=initial_belief,
        sequence=(),
        used_measurements=frozenset(),
        depth=0,
        identified=root_identified,
        converged=False,
    )

    pending = [0]
    while pending:
        node = pending.pop()
        belief = tree.nodes[node]["belief_state"]
        used = tree.nodes[node]["used_measurements"]
        if len(belief) == 1:
            continue

        transitions = []
        for measurement in available:
            if measurement in used:
                continue
            outcome = get_outcome(measurement, counterfeit_coins)
            posterior = tuple(
                sorted(
                    (
                        candidate
                        for candidate in belief
                        if get_outcome(measurement, candidate) == outcome
                    ),
                    key=lambda scenario: tuple(sorted(scenario)),
                ),
            )
            transitions.append((measurement, outcome, posterior))

        if not any(posterior != belief for _, _, posterior in transitions):
            tree.nodes[node]["converged"] = True
            continue

        terminal_children: dict[BeliefState, int] = {}
        for measurement, outcome, posterior in transitions:
            sequence = (*tree.nodes[node]["sequence"], measurement)
            used_measurements = used | {measurement}
            remaining = tuple(
                candidate
                for candidate in available
                if candidate not in used_measurements
            )
            child_is_identified = len(posterior) == 1
            child_is_converged = not child_is_identified and not any(
                _posterior_for(
                    posterior,
                    candidate_measurement,
                    counterfeit_coins,
                )
                != posterior
                for candidate_measurement in remaining
            )
            is_terminal = child_is_identified or child_is_converged

            if is_terminal and posterior in terminal_children:
                child = terminal_children[posterior]
                tree.edges[node, child]["measurement"].append(measurement)
                tree.edges[node, child]["outcome"].append(outcome)
                tree.nodes[child]["sequences"].append(sequence)
                tree.nodes[child]["used_measurement_sets"].append(used_measurements)
                continue

            child = tree.number_of_nodes()
            tree.add_node(
                child,
                belief_state=posterior,
                sequence=sequence,
                sequences=[sequence],
                used_measurements=used_measurements,
                used_measurement_sets=[used_measurements],
                depth=len(sequence),
                identified=child_is_identified,
                converged=child_is_converged,
            )
            tree.add_edge(
                node,
                child,
                measurement=[measurement],
                outcome=[outcome],
            )
            if is_terminal:
                terminal_children[posterior] = child
            else:
                pending.append(child)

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


def _posterior_for(
    belief: BeliefState,
    measurement: Measurement,
    counterfeit_type: Type,
) -> BeliefState:
    outcome = get_outcome(measurement, counterfeit_type)
    return tuple(
        sorted(
            (
                candidate
                for candidate in belief
                if get_outcome(measurement, candidate) == outcome
            ),
            key=lambda scenario: tuple(sorted(scenario)),
        ),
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
