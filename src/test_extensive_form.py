"""Tests that condensing preserves every trajectory of the extensive form.

The reference below enumerates the uncondensed game directly from the rules:
at each state (belief, used measurements) every unused measurement may be
played -- including non-splitting ones, which leave the belief unchanged --
and the game ends when the counterfeit is identified or no unused
measurement can split the belief. The condensed graph must represent every
prefix and every maximal trajectory of that enumeration.
"""

from collections import defaultdict
from itertools import combinations

import networkx as nx

from balance_puzzle import (
    BeliefState,
    CounterfeitType,
    Measurement,
    get_outcome,
    possible_measurements,
)
from game_theory import build_extensive_form

COINS = ("A", "B", "C", "D")
AVAILABLE = possible_measurements(COINS)


def check(description: str, result: bool) -> None:
    """Print and assert a single expectation."""
    status = "OK" if result else "FAIL"
    print(f"[{status}] {description}")
    assert result, description


def _partition(belief: BeliefState, measurement: Measurement) -> dict[int, BeliefState]:
    groups: dict[int, list[tuple[str, ...]]] = {}
    for scenario in belief:
        groups.setdefault(get_outcome(measurement, scenario), []).append(scenario)
    return {outcome: tuple(sorted(group)) for outcome, group in groups.items()}


def _reference(
    counterfeit_count: int,
    true_type: tuple[str, ...] | None,
) -> tuple[dict[tuple[BeliefState, int], set[tuple[Measurement, ...]]], set]:
    """Enumerate all prefixes and maximal trajectories of the uncondensed game."""
    initial = tuple(combinations(COINS, counterfeit_count))
    prefixes: dict[tuple[BeliefState, int], set[tuple[Measurement, ...]]] = defaultdict(
        set,
    )
    maximal: set[tuple[tuple[Measurement, int], ...]] = set()
    stack: list[
        tuple[BeliefState, tuple[tuple[Measurement, int], ...], tuple[Measurement, ...]]
    ] = [(initial, (), ())]
    while stack:
        belief, steps, sequence = stack.pop()
        prefixes[(belief, len(sequence))].add(sequence)
        groups_by_measurement = {
            measurement: _partition(belief, measurement)
            for measurement in AVAILABLE
            if measurement not in sequence
        }
        terminal = len(belief) == 1 or not any(
            len(groups) > 1 for groups in groups_by_measurement.values()
        )
        if terminal:
            maximal.add(steps)
            continue
        for measurement, groups in groups_by_measurement.items():
            outcomes = (
                [
                    (
                        get_outcome(measurement, true_type),
                        groups[get_outcome(measurement, true_type)],
                    ),
                ]
                if true_type is not None
                else list(groups.items())
            )
            for outcome, posterior in outcomes:
                stack.append(
                    (
                        posterior,
                        (*steps, (measurement, outcome)),
                        (*sequence, measurement),
                    ),
                )
    return dict(prefixes), maximal


def _edge_pairs(
    graph: nx.DiGraph,
    source: int,
    target: int,
) -> set[tuple[Measurement, int]]:
    data = graph.edges[source, target]
    measurements = data["measurement"]
    if not isinstance(measurements, list):
        measurements = [measurements]
    outcomes = data["outcome"]
    if not isinstance(outcomes, list):
        outcomes = [outcomes]
    return set(zip(measurements, outcomes, strict=True))


def verify(
    description: str,
    counterfeit_type: CounterfeitType | int,
    count: int,
    true_type: tuple[str, ...] | None,
) -> bool:
    """Compare one condensed graph against the uncondensed reference game."""
    graph = build_extensive_form(counterfeit_type, COINS)
    prefixes, maximal = _reference(count, true_type)

    condensed_keys = {
        (data["belief_state"], data["depth"]) for data in graph.nodes.values()
    }
    check(
        f"{description}: nodes are unique per (belief, depth) and form a DAG",
        len(condensed_keys) == graph.number_of_nodes()
        and nx.is_directed_acyclic_graph(graph),
    )

    # Walk the condensed edges along measurement-distinct paths that stop
    # where the path's own used set makes the belief terminal. Such paths
    # are exactly the histories of the uncondensed game: the condensed
    # graph stores no histories, so prefixes are recovered by walking.
    reconstructed: set[tuple[tuple[Measurement, int], ...]] = set()
    condensed_prefixes: dict[tuple[BeliefState, int], set] = {}
    stack: list[
        tuple[int, tuple[tuple[Measurement, int], ...], frozenset[Measurement]]
    ] = [(graph.graph["root"], (), frozenset())]
    while stack:
        node, steps, used = stack.pop()
        belief = graph.nodes[node]["belief_state"]
        sequence = tuple(measurement for measurement, _ in steps)
        condensed_prefixes.setdefault((belief, len(sequence)), set()).add(sequence)
        terminal = len(belief) == 1 or not any(
            len(_partition(belief, measurement)) > 1
            for measurement in AVAILABLE
            if measurement not in used
        )
        if terminal:
            reconstructed.add(steps)
            continue
        for target in graph.successors(node):
            for measurement, outcome in _edge_pairs(graph, node, target):
                if measurement not in used:
                    stack.append(
                        (
                            target,
                            (*steps, (measurement, outcome)),
                            used | {measurement},
                        ),
                    )
    check(
        f"{description}: every uncondensed prefix is a condensed path, "
        "and no spurious paths are added",
        condensed_prefixes == prefixes,
    )
    check(
        f"{description}: maximal trajectories at condensed leaves match ({len(maximal)})",
        reconstructed == maximal,
    )

    walkable = True
    has_pass_step = False
    for trajectory in maximal:
        node = graph.graph["root"]
        beliefs = [graph.nodes[node]["belief_state"]]
        for measurement, outcome in trajectory:
            successors = [
                target
                for target in graph.successors(node)
                if (measurement, outcome) in _edge_pairs(graph, node, target)
            ]
            if len(successors) != 1:
                walkable = False
                break
            node = successors[0]
            beliefs.append(graph.nodes[node]["belief_state"])
        has_pass_step = has_pass_step or any(
            beliefs[i] == beliefs[i - 1] for i in range(1, len(beliefs))
        )
        if not walkable:
            break
    check(f"{description}: every trajectory walks the condensed edges", walkable)
    print(
        f"      {description}: {graph.number_of_nodes()} nodes, "
        f"{graph.number_of_edges()} edges, max depth "
        f"{max(depth for _, depth in condensed_keys)}, "
        f"trajectory lengths {sorted({len(t) for t in maximal})}, "
        f"non-splitting (pass) steps present: {has_pass_step}",
    )
    return has_pass_step


check(
    "full k=1 has non-splitting steps (3-round games)",
    verify("full k=1", 1, 1, None),
)
verify("full k=2", 2, 2, None)
verify("type-specific A", "A", 1, ("A",))
verify("type-specific (A, B)", ("A", "B"), 2, ("A", "B"))
print("all checks passed")
