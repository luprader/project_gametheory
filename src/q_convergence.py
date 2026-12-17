"""Measure how often Q-learning plays the optimal (exact) strategy during training.

Optimal = the actions ``solve_exact`` returns for a state (backward induction,
subgame-perfect). Training is split into intervals of ``interval`` episodes.
``train`` reports every move to a ``ConvergenceTracker`` through its
``on_move`` hook, and for every interval and player the tracker computes:

* played rate:  percentage of the moves played in the interval that were
  optimal. It includes epsilon exploration, so it stays below 100 % while
  epsilon > 0.
* greedy rate:  percentage of those moves in which the greedy choice (highest
  Q) would have been optimal, whether or not it was played: what the players
  have learned. Ties in Q count fractionally, as ``_argmax`` breaks them at
  random.
* random rate:  what uniformly random moves would score in the same states;
  the baseline to compare against.

Typical use::

    Q, conv = train_with_convergence(game, episodes=100_000, interval=1000)
    plot_convergence(conv)
    converged_at(conv, threshold=0.95)
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from q_learning_wille import BalanceGame, solve_exact, train

type State = tuple
type Exact = Callable[[State], tuple[list[float], list[int]]]

PLAYED_COLOR = "#7aa6e0"
GREEDY_COLOR = "#1f4e9c"
RANDOM_COLOR = "#9e9e9e"


def greedy_actions(q_table: Mapping, state: State, actions: Sequence[int]) -> list[int]:
    """All actions tied for the highest Q-value in ``state``.

    Reads with ``.get`` so that looking does not add entries to the
    defaultdict (missing entries are 0, exactly as ``train`` treats them).
    """
    values = [q_table.get((state, a), 0.0) for a in actions]
    best = max(values)
    return [a for a, v in zip(actions, values, strict=True) if v == best]


@dataclass
class ConvergenceResult:
    """Per-interval statistics. Arrays of shape (n_intervals, 2): column = player."""

    episode: np.ndarray  # first episode of each interval, shape (n_intervals,)
    moves: np.ndarray  # moves made in the interval
    played_rate: np.ndarray
    greedy_rate: np.ndarray
    random_rate: np.ndarray
    explored_share: np.ndarray  # share of moves that were random epsilon moves
    eps_floor_episode: int  # episode where epsilon stops decreasing


class ConvergenceTracker:
    """``on_move`` callback for ``train`` that counts optimal moves per interval.

    Args:
        game: The game being trained (only used for its legal actions).
        exact: ``solve_exact(game, gamma)``, with the same gamma as training.
        episodes: Number of training episodes.
        interval: Number of episodes per measurement interval.

    """

    def __init__(
        self,
        game: BalanceGame,
        exact: Exact,
        episodes: int,
        interval: int = 1000,
    ) -> None:
        """Allocate one counter row per interval."""
        self.game, self.exact = game, exact
        self.episodes, self.interval = episodes, interval
        n = -(-episodes // interval)  # ceil division
        self._moves = np.zeros((n, 2))
        self._played = np.zeros((n, 2))
        self._greedy = np.zeros((n, 2))
        self._random = np.zeros((n, 2))
        self._explored = np.zeros((n, 2))
        self._optimal: dict[State, tuple[frozenset[int], float]] = {}

    def _optimal_info(self, state: State) -> tuple[frozenset[int], float]:
        """Optimal actions in ``state`` and the share of legal actions they are."""
        if state not in self._optimal:
            optimal = frozenset(self.exact(state)[1])
            share = len(optimal) / len(self.game.actions(state))
            self._optimal[state] = (optimal, share)
        return self._optimal[state]

    def __call__(
        self,
        ep: int,
        player: int,
        state: State,
        action: int,
        explored: bool,
        q_tables: Sequence[Mapping],
    ) -> None:
        """Record one move (signature required by ``train``'s ``on_move``)."""
        optimal, random_share = self._optimal_info(state)
        greedy = greedy_actions(q_tables[player], state, self.game.actions(state))
        i, p = ep // self.interval, player
        self._moves[i, p] += 1
        self._played[i, p] += action in optimal
        self._greedy[i, p] += sum(a in optimal for a in greedy) / len(greedy)
        self._random[i, p] += random_share
        self._explored[i, p] += explored

    def result(self) -> ConvergenceResult:
        """Turn the counters into rates (NaN where a player made no moves)."""
        with np.errstate(invalid="ignore", divide="ignore"):
            played, greedy, random_, explored = (
                c / self._moves
                for c in (self._played, self._greedy, self._random, self._explored)
            )
        return ConvergenceResult(
            episode=np.arange(len(self._moves)) * self.interval,
            moves=self._moves.copy(),
            played_rate=played,
            greedy_rate=greedy,
            random_rate=random_,
            explored_share=explored,
            eps_floor_episode=int(0.8 * self.episodes),
        )


def train_with_convergence(
    game: BalanceGame,
    *,
    episodes: int = 200_000,
    gamma: float = 1.0,
    interval: int = 1000,
    exact: Exact | None = None,
    progress: bool = True,
    **train_kwargs: float,
) -> tuple[Sequence[Mapping], ConvergenceResult]:
    """Run ``train`` and measure the optimal-move percentage per interval.

    Training is identical to ``train(game, episodes=..., gamma=..., ...)``
    with the same seed: the tracker only observes. Extra keyword arguments
    (alpha_min, eps_start, eps_end, seed) are passed on to ``train``.

    The exact solution is computed with the same gamma unless ``exact`` is
    given. For large games the first call explores every reachable state,
    which can take long; reuse ``exact`` across runs where possible.
    The exact solve runs first, as its own step, then training; with
    ``progress`` both print elapsed time and an estimate of the time left.
    """
    if exact is None:
        exact = solve_exact(game, gamma, progress=progress)
    if progress:
        print("solving exact game (backward induction) ...", flush=True)
    exact(game.root())  # solve now rather than inside the first training move
    if progress:
        print("exact game solved; training ...", flush=True)
    tracker = ConvergenceTracker(game, exact, episodes, interval)
    q_tables = train(
        game,
        episodes=episodes,
        gamma=gamma,
        on_move=tracker,
        progress=progress,
        **train_kwargs,
    )
    return q_tables, tracker.result()


def converged_at(
    result: ConvergenceResult,
    threshold: float = 0.95,
    rate: str = "greedy",
) -> list[int | None]:
    """First episode from which ``rate`` stays >= ``threshold`` until the end.

    ``rate`` is "greedy" or "played". Returns one value per player; None if
    the rate never stays above the threshold. Intervals without moves are
    ignored.
    """
    values = result.greedy_rate if rate == "greedy" else result.played_rate
    episodes: list[int | None] = []
    for p in (0, 1):
        v = values[:, p]
        has_moves = ~np.isnan(v)
        below = np.flatnonzero(has_moves & (v < threshold))
        after = below[-1] + 1 if below.size else 0
        later = np.flatnonzero(has_moves[after:])
        episodes.append(
            int(result.episode[after + later[0]]) if later.size else None,
        )
    return episodes


def plot_convergence(
    result: ConvergenceResult,
    axes: Sequence[Axes] | None = None,
) -> Sequence[Axes]:
    """One panel per player: greedy and played optimal-move rates."""
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for p, ax in enumerate(axes):
        x = result.episode
        ax.plot(
            x,
            result.greedy_rate[:, p],
            color=GREEDY_COLOR,
            lw=2,
            label="greedy choice optimal",
        )
        ax.plot(
            x,
            result.played_rate[:, p],
            color=PLAYED_COLOR,
            lw=2,
            label="played move optimal",
        )
        ax.axvline(result.eps_floor_episode, color=RANDOM_COLOR, lw=1, ls=":")
        ax.text(
            result.eps_floor_episode,
            0.02,
            " ε reaches floor",
            color="#555555",
            fontsize=8,
        )
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_xlabel("episode")
        ax.set_title(f"P{p + 1}", loc="left")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("share of moves that are optimal")
    axes[0].legend(loc="lower right", fontsize=8)
    return axes
