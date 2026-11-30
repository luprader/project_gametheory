"""Trajectory trees for the balance puzzle with one heavier counterfeit coin.

The balance puzzle asks which coin is counterfeit, given that the counterfeit
is strictly heavier than genuine coins. A measurement compares two equally sized
groups of coins. Because the two pans are interchangeable, a measurement is
represented as a frozenset of two frozensets of coin labels. This makes
equivalent measurements collapse to the same element when measurements are
collected in a set.

The balance has three possible outcomes, encoded as ``+1`` (the left pan is
heavier), ``-1`` (the right pan is heavier), and ``0`` (the pans balance). The
positive pan is chosen deterministically by sorting the two pans, so swapping
the pans is the same measurement with the sign of every outcome reversed.
"""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
from networkx.drawing.nx_agraph import graphviz_layout

type Coin = str
type Hypothesis = Coin  # just which coin is counterfeit (always heavier)
type Measurement = frozenset[frozenset[Coin]]

__all__ = [
    "build_trajectory_tree",
    "plot_trajectory_tree",
    "possible_measurements",
]


def possible_measurements(coins: Sequence[Coin]) -> set[Measurement]:
    """Construct every useful measurement for the given coins.

    A useful measurement places the same positive number of coins on each pan.
    This implies that the total number of weighed coins is even. The pans are
    unordered, so ``{{A, B}, {C, D}}`` and ``{{C, D}, {A, B}}`` are the same
    measurement and appear only once.

    Args:
        coins: Coin labels. Each label must be unique.

    Returns:
        All measurements that can be made with the coins.

    Raises:
        ValueError: If a coin label occurs more than once.

    """
    labels = tuple(coins)
    if len(set(labels)) != len(labels):
        msg = "coin labels must be unique"
        raise ValueError(msg)

    measurements: set[Measurement] = set()
    for pan_size in range(1, len(labels) // 2 + 1):
        for left in combinations(labels, pan_size):
            remaining = tuple(coin for coin in labels if coin not in left)
            for right in combinations(remaining, pan_size):
                measurements.add(frozenset((frozenset(left), frozenset(right))))
    return measurements


def build_trajectory_tree(
    coins: Sequence[Coin],
    measurements: Iterable[Measurement] | None = None,
) -> nx.DiGraph:
    """Build the full tree of possible trajectories for the balance puzzle.

    Each node is a knowledge state: the set of possible counterfeit coins.
    A hypothesis is simply a coin label (the counterfeit is always heavier).
    The root contains all ``len(coins)`` hypotheses.

    Each edge is labelled with the measurement that was made and the outcome
    that was observed. A measurement is only expanded when it can produce more
    than one outcome. Uninformative measurements would leave the knowledge
    state unchanged.

    To make the game finite, measurements cannot be repeated along any path
    from the root. This ensures the tree depth is bounded by the number of
    available measurements.

    Args:
        coins: Coin labels.
        measurements: Optional measurements to use. Defaults to
            :func:`possible_measurements`.

    Returns:
        A directed tree whose root is the initial knowledge state.
        Node attributes: ``state`` (frozenset of possible counterfeit coins),
        ``depth`` (int), ``used_measurements`` (frozenset of Measurement).
        Edge attributes: ``measurement`` (Measurement), ``outcome`` (int).

    """
    labels = tuple(coins)
    available = (
        tuple(measurements)
        if measurements is not None
        else tuple(possible_measurements(labels))
    )
    ordered_measurements = tuple(sorted(available, key=_measurement_key))
    root_state = frozenset(labels)  # all coins are possible

    tree = nx.DiGraph()
    tree.add_node(
        0,
        state=root_state,
        depth=0,
        used_measurements=frozenset(),
    )

    def expand(
        node: int,
        state: frozenset[Hypothesis],
        depth: int,
        used_measurements: frozenset[Measurement],
    ) -> None:
        if len(state) <= 1:
            return

        # Filter out already-used measurements
        for measurement in ordered_measurements:
            if measurement in used_measurements:
                continue

            branches = _split_state(state, measurement)
            if len(branches) <= 1:
                continue

            for outcome in sorted(branches, reverse=True):
                child_state = branches[outcome]
                child = len(tree)
                new_used = frozenset({*used_measurements, measurement})
                tree.add_node(
                    child,
                    state=child_state,
                    depth=depth + 1,
                    used_measurements=new_used,
                )
                tree.add_edge(
                    node,
                    child,
                    measurement=measurement,
                    outcome=outcome,
                )
                expand(child, child_state, depth + 1, new_used)

    expand(0, root_state, 0, frozenset())
    return tree


def plot_trajectory_tree(
    tree: nx.DiGraph,
    *,
    output_path: str | Path | None = None,
    show: bool = False,
) -> None:
    """Plot a trajectory tree using Graphviz circo layout.

    Args:
        tree: Tree returned by :func:`build_trajectory_tree`.
        output_path: Optional path where the figure is saved.
        show: Whether to open an interactive window after drawing.

    Raises:
        ValueError: If the tree has no nodes.

    """
    if tree.number_of_nodes() == 0:
        msg = "cannot plot an empty trajectory tree"
        raise ValueError(msg)

    # Use Graphviz circo for radial layout
    positions = graphviz_layout(tree, prog="circo", root="0")
    states = nx.get_node_attributes(tree, "state")

    # Size scales with node count
    size = max(8.0, 0.015 * tree.number_of_nodes())
    figure, axes = plt.subplots(figsize=(size, size))

    node_colors = [
        "#d62728" if len(states[node]) == 1 else "#1f77b4" for node in tree.nodes
    ]

    nx.draw_networkx_edges(
        tree,
        positions,
        ax=axes,
        arrows=False,
        width=0.25,
        alpha=0.3,
    )
    nx.draw_networkx_nodes(
        tree,
        positions,
        ax=axes,
        node_size=4,
        node_color=node_colors,
        linewidths=0,
    )

    # Label only the root
    root = next(node for node, in_degree in tree.in_degree() if in_degree == 0)
    root_label = {root: _state_label(states[root])}
    nx.draw_networkx_labels(
        tree,
        positions,
        labels=root_label,
        ax=axes,
        font_size=7,
    )

    axes.set_title(
        f"Balance-puzzle trajectories ({tree.number_of_nodes()} states, "
        f"{tree.number_of_edges()} transitions, counterfeit always heavier)",
        pad=15,
    )
    axes.set_aspect("equal")
    axes.set_axis_off()
    figure.tight_layout()

    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=200, bbox_inches="tight")

    if show:
        plt.show()

    plt.close(figure)


def main() -> None:
    """Build, inspect, and plot the four-coin trajectory tree."""
    coins = ("A", "B", "C", "D")
    measurements = possible_measurements(coins)
    tree = build_trajectory_tree(coins, measurements)

    leaves = sum(1 for _, out_degree in tree.out_degree() if out_degree == 0)
    print(f"Coins: {', '.join(coins)}")
    print(f"Useful measurements: {len(measurements)}")
    print(f"Tree nodes: {tree.number_of_nodes()}")
    print(f"Tree edges: {tree.number_of_edges()}")
    print(f"Leaves: {leaves}")
    print(f"Max depth: {max(d['depth'] for _, d in tree.nodes(data=True))}")

    output_path = Path("balance_puzzle_4_coins.png")
    plot_trajectory_tree(tree, output_path=output_path)
    print(f"Saved plot to {output_path.resolve()}")


def _measurement_key(
    measurement: Measurement,
) -> tuple[tuple[Coin, ...], tuple[Coin, ...]]:
    left, right = _ordered_pans(measurement)
    return tuple(sorted(left)), tuple(sorted(right))


def _ordered_pans(
    measurement: Measurement,
) -> tuple[frozenset[Coin], frozenset[Coin]]:
    pans = sorted(measurement, key=lambda pan: tuple(sorted(pan)))
    return pans[0], pans[1]


def _outcome(measurement: Measurement, hypothesis: Hypothesis) -> int:
    """Outcome of a measurement if hypothesis is true.

    Returns +1 if left pan is heavier (counterfeit on left),
    -1 if right pan is heavier (counterfeit on right),
    0 if pans balance (counterfeit not on either pan).
    """
    left, right = _ordered_pans(measurement)

    if hypothesis in left:
        return 1
    if hypothesis in right:
        return -1
    return 0


def _split_state(
    state: frozenset[Hypothesis],
    measurement: Measurement,
) -> dict[int, frozenset[Hypothesis]]:
    """Split a knowledge state by measurement outcomes."""
    groups: defaultdict[int, set[Hypothesis]] = defaultdict(set)
    for hypothesis in state:
        groups[_outcome(measurement, hypothesis)].add(hypothesis)
    return {outcome: frozenset(group) for outcome, group in groups.items()}


def _state_label(state: frozenset[Hypothesis]) -> str:
    if len(state) == 1:
        return next(iter(state))
    return f"{{{', '.join(sorted(state))}}}"


if __name__ == "__main__":
    main()
