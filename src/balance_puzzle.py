"""Bayesian-game primitives for the balance puzzle with equal-weight counterfeits.

A type is the set of counterfeit coins. All counterfeit coins have the same
positive weight difference from a genuine coin, so a weighing's result depends
on the difference in counterfeit counts between its pans.
"""

from collections.abc import Iterable, Sequence
from itertools import combinations
from math import log2
from typing import Literal

type Coin = str
type Type = tuple[Coin, ...]
type CounterfeitType = Coin | Iterable[Coin]
type Pan = tuple[Coin, ...]
type Measurement = tuple[Pan, Pan]
type BeliefState = tuple[Type, ...]
type Outcome = Literal[-1, 0, 1]

__all__ = [
    "BeliefState",
    "Coin",
    "CounterfeitType",
    "Measurement",
    "Outcome",
    "Pan",
    "Type",
    "entropy",
    "get_outcome",
    "information_gain",
    "possible_belief_states",
    "possible_measurements",
]


def possible_measurements(coins: Sequence[Coin]) -> tuple[Measurement, ...]:
    """Return pan comparisons ordered by pan size, then alphabetically."""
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
    return tuple(
        sorted(
            measurements,
            key=lambda measurement: (len(measurement[0]), *measurement),
        ),
    )


def get_outcome(measurement: Measurement, counterfeit_type: CounterfeitType) -> Outcome:
    """Return -1 for left-heavy, 0 for balance, and +1 for right-heavy.

    A string denotes a one-coin type; an iterable of labels denotes a
    multi-coin counterfeit type. Equal numbers of counterfeit coins on both
    pans balance.
    """
    counterfeit_coins = _as_type(counterfeit_type)
    left, right = measurement
    difference = sum(coin in counterfeit_coins for coin in left) - sum(
        coin in counterfeit_coins for coin in right
    )
    return -1 if difference > 0 else 1 if difference < 0 else 0


def entropy(belief: BeliefState) -> float:
    """Shannon entropy of a uniform distribution over the belief state.

    Since each remaining coin is equally likely to be counterfeit, the
    distribution is always uniform and entropy simplifies to log2(n).
    Returns 0 for a singleton (counterfeit identified).
    """
    n = len(belief)
    return log2(n) if n > 1 else 0.0


def information_gain(measurement: Measurement, belief: BeliefState) -> float:
    """Compute the expected entropy reduction from making this measurement.
    
    Partitions the belief state by the three possible outcomes (-1, 0, +1)
    and computes the prior entropy minus the expected posterior entropy.
    A value of 0 means the measurement is useless given the current belief.
    """
    prior = entropy(belief)
    partitions: dict[Outcome, set[Type]] = {}
    for coin in belief:
        outcome = get_outcome(measurement, coin)
        partitions.setdefault(outcome, set()).add(coin)
    expected_posterior = sum(
        (len(part) / len(belief)) * entropy(frozenset(part))
        for part in partitions.values()
    )
    return prior - expected_posterior


def possible_belief_states(
    coins: Sequence[Coin],
    counterfeit_count: int = 1,
) -> tuple[BeliefState, ...]:
    """Return reachable belief states as tuples, sorted by size and alphabetically.

    Each belief state is a tuple of candidate scenarios ordered by their coin
    labels. The returned tuple is ordered by belief-state size, then by those
    candidate scenarios.
    """
    labels = tuple(sorted(coins))
    if len(set(labels)) != len(labels):
        msg = "coin labels must be unique"
        raise ValueError(msg)
    if not labels:
        msg = "at least one coin is required"
        raise ValueError(msg)
    if not 1 <= counterfeit_count <= len(labels):
        msg = "counterfeit_count must be between one and the number of coins"
        raise ValueError(msg)

    measurements = possible_measurements(labels)
    initial = tuple(
        sorted(
            (
                tuple(counterfeits)
                for counterfeits in combinations(labels, counterfeit_count)
            ),
            key=lambda scenario: tuple(sorted(scenario)),
        ),
    )
    states = {initial}
    pending = [initial]
    while pending:
        belief_state = pending.pop()
        for measurement in measurements:
            outcome_groups: dict[Outcome, set[Type]] = {}
            for counterfeit_type in belief_state:
                outcome = get_outcome(measurement, counterfeit_type)
                outcome_groups.setdefault(outcome, set()).add(counterfeit_type)
            for possible_types in outcome_groups.values():
                posterior = tuple(
                    sorted(
                        possible_types,
                        key=lambda scenario: tuple(sorted(scenario)),
                    ),
                )
                if posterior not in states:
                    states.add(posterior)
                    pending.append(posterior)

    return tuple(
        sorted(
            states,
            key=lambda state: (
                len(state),
                tuple(tuple(sorted(scenario)) for scenario in state),
            ),
        ),
    )


def _as_type(counterfeit_type: CounterfeitType) -> Type:
    scenario = (
        (counterfeit_type,)
        if isinstance(counterfeit_type, str)
        else tuple(sorted(set(counterfeit_type)))
    )
    if not scenario:
        msg = "a counterfeit type must contain at least one coin"
        raise ValueError(msg)
    return scenario
