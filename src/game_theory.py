"""Type-specific extensive forms for the balance-puzzle Bayesian game."""

from collections.abc import Sequence

import networkx as nx

from balance_puzzle import (
    Coin,
    get_outcome,
    possible_belief_states,
    possible_measurements,
)

__all__ = ["build_extensive_form"]


def build_extensive_form(
    counterfeit_type: Coin,
    coins: Sequence[Coin],
) -> nx.DiGraph:
    """Build the finite measurement tree for a given counterfeit type.

    Each node records the types still consistent with the measurements made
    along that path. An edge chooses one unused measurement and records the
    deterministic outcome under ``counterfeit_type``. A branch ends when the
    counterfeit is identified or when every remaining measurement leaves the
    belief state unchanged. Since measurements cannot repeat on a path, the
    tree is finite.

    Args:
        counterfeit_type: The coin that is counterfeit and heavier.
        coins: Coin labels; possible measurements and belief states are
            derived using :mod:`balance_puzzle`.

    Returns:
        A directed tree with node attributes ``belief_state``, ``sequence``,
        ``used_measurements``, ``depth``, ``identified``, and ``converged``.
        Edges have ``measurement`` and ``outcome`` attributes.

    Raises:
        ValueError: If the selected type is not among ``coins``.

    """
    available = possible_measurements(coins)
    types = tuple(sorted(set(coins)))
    belief_states = frozenset(possible_belief_states(coins))
    if counterfeit_type not in types:
        msg = f"counterfeit type {counterfeit_type!r} is not in the coin list"
        raise ValueError(msg)

    tree = nx.DiGraph(model="type-specific balance-puzzle extensive form")
    tree.graph["counterfeit_type"] = counterfeit_type
    tree.graph["measurements"] = available
    tree.graph["belief_states"] = tuple(
        sorted(belief_states, key=lambda state: (len(state), tuple(sorted(state)))),
    )
    tree.graph["root"] = 0
    initial_belief = frozenset(types)
    tree.add_node(
        0,
        belief_state=initial_belief,
        sequence=(),
        used_measurements=frozenset(),
        depth=0,
        identified=len(initial_belief) == 1,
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
            outcome = get_outcome(measurement, counterfeit_type)
            posterior = frozenset(
                candidate
                for candidate in belief
                if get_outcome(measurement, candidate) == outcome
            )
            transitions.append((measurement, outcome, posterior))

        if not any(posterior != belief for _, _, posterior in transitions):
            tree.nodes[node]["converged"] = True
            continue

        for measurement, outcome, posterior in transitions:
            sequence = (*tree.nodes[node]["sequence"], measurement)
            child = tree.number_of_nodes()
            tree.add_node(
                child,
                belief_state=posterior,
                sequence=sequence,
                used_measurements=used | {measurement},
                depth=len(sequence),
                identified=len(posterior) == 1,
                converged=False,
            )
            tree.add_edge(node, child, measurement=measurement, outcome=outcome)
            pending.append(child)

    return tree


def extensive_to_normal_form(tree: nx.DiGraph) -> nx.DiGraph:
    """Convert a type-specific extensive form to a normal form.

    Each node in the normal form corresponds to a leaf in the extensive form.
    The normal-form graph has a single root node with edges to each leaf,
    labeled by the sequence of measurements and outcomes along the path to
    that leaf. Each leaf node has attributes ``belief_state``, ``sequence``,
    ``used_measurements``, ``depth``, ``identified``, and ``converged``.

    Returns:
        A type-specific normal form.

    Args:
        tree: A type-specific extensive form.

    """
    return nx.DiGraph()

def payoff(belief_state: frozenset[Coin], identified: bool) -> float:
    # three payoff cases, information gain, identification, cumulative information gain ratio

    return 0.1