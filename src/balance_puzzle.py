"""Bayesian-game primitives for the one-heavier-counterfeit balance puzzle.

Each counterfeit scenario is a type: the coin that is heavier. A belief state
is the set of types still possible after the observed measurements.
"""

from collections.abc import Sequence
from itertools import combinations
from typing import Literal

type Coin = str
type Type = Coin
type Pan = tuple[Coin, ...]
type Measurement = tuple[Pan, Pan]
type BeliefState = frozenset[Type]
type Outcome = Literal[-1, 0, 1]

__all__ = [
    "BeliefState",
    "Coin",
    "Measurement",
    "Outcome",
    "Type",
    "get_outcome",
    "possible_belief_states",
    "possible_measurements",
]


def possible_measurements(coins: Sequence[Coin]) -> tuple[Measurement, ...]:
    """Return every equal-sized, disjoint, nonempty pan comparison.

    Coins in each pan and the pans themselves are alphabetically ordered. The
    returned tuple is also sorted, so its order is deterministic.

    Raises:
        ValueError: If coin labels are not unique.

    """
    labels = tuple(sorted(coins))
    if len(set(labels)) != len(labels):
        msg = "coin labels must be unique"
        raise ValueError(msg)

    measurements = set()
    for size in range(1, len(labels) // 2 + 1):
        for left in combinations(labels, size):
            remaining = tuple(coin for coin in labels if coin not in left)
            for right in combinations(remaining, size):
                measurements.add((left, right) if left < right else (right, left))
    return tuple(sorted(measurements))


def get_outcome(measurement: Measurement, counterfeit_type: Type) -> Outcome:
    """Return -1 for left-heavy, 0 for balance, and +1 for right-heavy."""
    left, right = measurement
    if counterfeit_type in left:
        return -1
    if counterfeit_type in right:
        return 1
    return 0


def possible_belief_states(coins: Sequence[Coin]) -> list[BeliefState]:
    """List all belief states reachable by conditioning on measurements.

    The initial belief state contains every counterfeit type. Each measurement
    partitions a belief state by its possible outcome; all nonempty resulting
    states are included. Measurements may be repeated, so this computes the
    finite closure over every measurement sequence.

    Raises:
        ValueError: If coin labels are duplicated or no coins are provided.

    """
    labels = tuple(sorted(coins))
    if len(set(labels)) != len(labels):
        msg = "coin labels must be unique"
        raise ValueError(msg)
    if not labels:
        msg = "at least one coin is required"
        raise ValueError(msg)

    measurements = possible_measurements(labels)
    initial = frozenset(labels)
    states = {initial}
    pending = [initial]
    while pending:
        belief = pending.pop()
        for measurement in measurements:
            outcomes: dict[Outcome, set[Type]] = {}
            for counterfeit in belief:
                outcomes.setdefault(get_outcome(measurement, counterfeit), set()).add(
                    counterfeit,
                )
            for possible_types in outcomes.values():
                posterior = frozenset(possible_types)
                if posterior not in states:
                    states.add(posterior)
                    pending.append(posterior)

    return sorted(states, key=lambda state: (len(state), tuple(sorted(state))))