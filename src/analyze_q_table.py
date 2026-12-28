"""Extract game metrics from learned Q-tables.

Both players follow the moves with the highest Q-value (exact ties are split
evenly, untried legal moves count as 0) and all probabilities are computed
exactly, not by simulation. Column names match ``results/sweep/summary_bi.csv``.

In a state that training never visited the Q-table says nothing. From there
on both players move uniformly at random until the game ends, and
``p_reach_unvisited`` reports how likely that is.

Usage: python src/analyze_q_table.py [--out results/rl]
re-analyses every table in ``<out>/q_table`` without training.
"""

import argparse
import csv
import gzip
import pickle
from collections import defaultdict
from collections.abc import Mapping, Sequence
from functools import cache, lru_cache
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

from balance_puzzle import _outcome_masks
from q_learning_wille import BalanceGame

type State = tuple[tuple, frozenset[int]]
type QTables = Sequence[Mapping[tuple[State, int], float]]

KEY_FIELDS = ["n_coins", "counterfeit_count", "payoff_mode"]
SETTING_FIELDS = ["gamma", "episodes"]
METRIC_FIELDS = [
    "expected_length",
    "min_length",
    "max_length",
    "p_player1_identifies",
    "p_player2_identifies",
    "p_unresolved",
    "expected_payoff_player1",
    "expected_payoff_player2",
    "payoff_share_player1",
    "payoff_share_player2",
    "p_reach_unvisited",
    "n_states_visited",
    "n_q_entries",
]
SEED_FIELDS = [*KEY_FIELDS, "seed", *SETTING_FIELDS, "n_measurements", *METRIC_FIELDS]
SPREAD_FIELDS = [m for m in METRIC_FIELDS if m not in ("min_length", "max_length")]
SUMMARY_FIELDS = [
    *KEY_FIELDS,
    *SETTING_FIELDS,
    "n_seeds",
    "n_measurements",
    *METRIC_FIELDS,
    *(f"{m}_std" for m in SPREAD_FIELDS),
]
INT_FIELDS = {
    "n_coins",
    "counterfeit_count",
    "seed",
    "episodes",
    "n_measurements",
    "min_length",
    "max_length",
    "n_states_visited",
    "n_q_entries",
}
NEGLIGIBLE = 1e-18  # probability below which a random-play branch is dropped


def save_q_table(path: Path, q_tables: QTables, counts: QTables, meta: dict) -> None:
    """Write both players' Q-values and visit counts, grouped by state."""
    players = []
    for q_table, visits in zip(q_tables, counts, strict=True):
        beliefs: dict[tuple, int] = {}
        rows: dict[State, tuple[int, tuple[int, ...], list, list, list]] = {}
        for (state, action), value in q_table.items():
            row = rows.get(state)
            if row is None:
                belief, used = state
                belief_id = beliefs.setdefault(belief, len(beliefs))
                row = (belief_id, tuple(sorted(used)), [], [], [])
                rows[state] = row
            row[2].append(action)
            row[3].append(value)
            row[4].append(visits[(state, action)])
        players.append({"beliefs": list(beliefs), "rows": list(rows.values())})
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wb", compresslevel=5) as f:
        pickle.dump({"meta": meta, "players": players}, f)
    tmp.replace(path)


def load_q_table(path: Path) -> tuple[dict[str, Any], list[dict], list[dict]]:
    """Read a file from ``save_q_table``: ``(settings, Q, visit counts)``."""
    with gzip.open(path, "rb") as f:
        data = pickle.load(f)
    q_tables, counts = [], []
    for player in data["players"]:
        q_table: dict = {}
        visits: dict = {}
        for belief_id, used, actions, values, ns in player["rows"]:
            state = (player["beliefs"][belief_id], frozenset(used))
            for action, value, n in zip(actions, values, ns, strict=True):
                q_table[(state, action)] = value
                visits[(state, action)] = n
        q_tables.append(q_table)
        counts.append(visits)
    return data["meta"], q_tables, counts


def _best_tried(q_table: Mapping) -> dict[State, tuple[float, list[int]]]:
    """Highest Q-value and the tried moves that attain it, per visited state."""
    best: dict[State, tuple[float, list[int]]] = {}
    for (state, action), value in q_table.items():
        known = best.get(state)
        if known is None or value > known[0]:
            best[state] = (value, [action])
        elif value == known[0]:
            known[1].append(action)
    return best


class _Totals:
    """Metrics added up while probability flows through the game."""

    def __init__(self) -> None:
        self.identified = [0.0, 0.0]
        self.payoff = [0.0, 0.0]
        self.unresolved = 0.0
        self.lengths: dict[int, float] = defaultdict(float)


def analyze(game: BalanceGame, q_tables: QTables) -> dict[str, float]:
    """Exact metrics of both players following their Q-tables greedily.

    Payoffs are undiscounted totals in the game's payoff mode, whatever gamma
    was used in training. ``game`` must be the game that was trained.
    """
    best = [_best_tried(q_table) for q_table in q_tables]
    totals = _Totals()

    # Rewards depend only on belief sizes, so any beliefs of those sizes do.
    @cache
    def reward(prior_size: int, posterior_size: int) -> float:
        return game.reward(game.initial[:prior_size], game.initial[:posterior_size])

    @cache
    def can_split(belief: tuple) -> bool:
        return any(
            len(game.groups(belief, a)) > 1 for a in range(len(game.measurements))
        )

    # unvisited[depth][belief] = probability of first leaving the table there.
    unvisited: dict[int, dict[tuple, float]] = {}
    level: dict[State, float] = {game.root(): 1.0}
    depth = 0
    while level:
        mover = depth % 2
        following: dict[State, float] = defaultdict(float)
        for state, reach in level.items():
            belief, used = state
            known = best[mover].get(state)
            if known is None:
                here = unvisited.setdefault(depth, defaultdict(float))
                here[belief] += reach
                continue
            value, moves = known
            if value <= 0.0:  # untried legal moves count as 0 and may tie or win
                untried = [
                    a for a in game.actions(state) if (state, a) not in q_tables[mover]
                ]
                if untried:
                    moves = untried if value < 0.0 else moves + untried
            share = reach / len(moves)
            for a in moves:
                next_used = used | {a}
                for posterior in game.groups(belief, a).values():
                    p = share * len(posterior) / len(belief)
                    totals.payoff[mover] += p * reward(len(belief), len(posterior))
                    if len(posterior) == 1:
                        totals.identified[mover] += p
                        totals.lengths[depth + 1] += p
                    elif not can_split(posterior):
                        totals.unresolved += p
                        totals.lengths[depth + 1] += p
                    else:
                        following[(posterior, next_used)] += p
        level = following
        depth += 1

    _play_randomly(game, unvisited, totals, reward)

    support = [d for d, p in totals.lengths.items() if p > 1e-15]
    pay1, pay2 = totals.payoff
    total_pay = pay1 + pay2
    return {
        "expected_length": sum(d * p for d, p in totals.lengths.items()),
        "min_length": min(support),
        "max_length": max(support),
        "p_player1_identifies": totals.identified[0],
        "p_player2_identifies": totals.identified[1],
        "p_unresolved": totals.unresolved,
        "expected_payoff_player1": pay1,
        "expected_payoff_player2": pay2,
        "payoff_share_player1": pay1 / total_pay if total_pay > 0 else 0.0,
        "payoff_share_player2": pay2 / total_pay if total_pay > 0 else 0.0,
        "p_reach_unvisited": sum(sum(b.values()) for b in unvisited.values()),
        "n_states_visited": sum(len(b) for b in best),
        "n_q_entries": sum(len(q_table) for q_table in q_tables),
    }


def _play_randomly(
    game: BalanceGame,
    entering: Mapping[int, Mapping[tuple, float]],
    totals: _Totals,
    reward: Any,  # noqa: ANN401
) -> None:
    """Add uniformly random play from the ``entering`` beliefs to ``totals``.

    A weighing already used can never split the current belief. So at a given
    depth exactly ``depth`` of the non-splitting weighings are gone, and random
    play depends on belief and depth only, not on which weighings were used.
    Beliefs are bitmasks over the initial scenarios here.
    """
    if not entering:
        return
    n_measurements = len(game.measurements)
    masks = _outcome_masks(game.coins, game.initial, game.measurements)
    scenario_bit = {scenario: 1 << i for i, scenario in enumerate(game.initial)}

    @lru_cache(maxsize=20_000)
    def splits(belief: int) -> tuple[int, tuple[tuple[int, float], ...]]:
        """Return the splitting weighing count and summed outcome weights."""
        count = 0
        weights: dict[int, int] = defaultdict(int)
        for outcomes in masks:
            parts = [part for mask in outcomes if (part := belief & mask)]
            if len(parts) > 1:
                count += 1
                for part in parts:
                    weights[part] += part.bit_count()
        size = belief.bit_count()
        return count, tuple((part, w / size) for part, w in weights.items())

    level: dict[int, float] = defaultdict(float)
    depth = min(entering)
    last_entry = max(entering)
    while level or depth <= last_entry:
        for belief, p in entering.get(depth, {}).items():
            level[sum(scenario_bit[scenario] for scenario in belief)] += p
        mover = depth % 2
        following: dict[int, float] = defaultdict(float)
        for belief, reach in level.items():
            count, outcomes = splits(belief)
            legal = n_measurements - depth
            if count == 0:
                totals.unresolved += reach
                totals.lengths[depth] += reach
                continue
            passing = reach * (legal - count) / legal
            if passing > NEGLIGIBLE:
                following[belief] += passing
            size = belief.bit_count()
            for posterior, weight in outcomes:
                p = reach * weight / legal
                new_size = posterior.bit_count()
                totals.payoff[mover] += p * reward(size, new_size)
                if new_size == 1:
                    totals.identified[mover] += p
                    totals.lengths[depth + 1] += p
                elif p > NEGLIGIBLE:
                    following[posterior] += p
        level = following
        depth += 1


def seed_row(meta: Mapping[str, Any], q_tables: QTables) -> dict[str, Any]:
    """Analyse one saved run and return its ``summary_by_seed.csv`` row."""
    game = BalanceGame(meta["coins"], meta["counterfeit_count"], meta["mode"])
    return {
        "n_coins": len(game.coins),
        "counterfeit_count": game.counterfeit_count,
        "payoff_mode": game.mode,
        "seed": meta["seed"],
        "gamma": meta["gamma"],
        "episodes": meta["episodes"],
        "n_measurements": len(game.measurements),
        **analyze(game, q_tables),
    }


def write_csv(path: Path, rows: Sequence[Mapping], fields: Sequence[str]) -> None:
    """Replace ``path`` in one step, so stopping never leaves half a file."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read_seed_rows(out_dir: Path) -> list[dict[str, Any]]:
    """Read ``summary_by_seed.csv`` with numbers converted (empty if missing)."""
    path = out_dir / "summary_by_seed.csv"
    if not path.exists():
        return []
    with open(path, newline="") as f:
        rows: list[dict[str, Any]] = list(csv.DictReader(f))
    for row in rows:
        for field, text in row.items():
            if field != "payoff_mode":
                row[field] = int(text) if field in INT_FIELDS else float(text)
    return rows


def write_summaries(rows: Sequence[Mapping[str, Any]], out_dir: Path) -> None:
    """Write ``summary_by_seed.csv`` and its seed averages, ``summary_rl.csv``.

    Metrics are means over seeds with population standard deviations, except
    ``min_length`` / ``max_length``, which are the extremes over all seeds.
    Seeds trained with different settings are never averaged together.
    """
    rows = sorted(rows, key=lambda r: tuple(r[f] for f in [*KEY_FIELDS, "seed"]))
    write_csv(out_dir / "summary_by_seed.csv", rows, SEED_FIELDS)
    groups: dict[tuple, list[Mapping[str, Any]]] = {}
    for row in rows:
        key = tuple(row[f] for f in [*KEY_FIELDS, *SETTING_FIELDS])
        groups.setdefault(key, []).append(row)
    summary = []
    for key in sorted(groups):
        group = groups[key]
        out = dict(zip([*KEY_FIELDS, *SETTING_FIELDS], key, strict=True))
        out["n_seeds"] = len(group)
        out["n_measurements"] = group[0]["n_measurements"]
        out["min_length"] = min(r["min_length"] for r in group)
        out["max_length"] = max(r["max_length"] for r in group)
        for metric in SPREAD_FIELDS:
            values = [r[metric] for r in group]
            out[metric] = fmean(values)
            out[f"{metric}_std"] = pstdev(values)
        summary.append(out)
    write_csv(out_dir / "summary_rl.csv", summary, SUMMARY_FIELDS)


def main() -> None:
    """Re-analyse all saved Q-tables and rewrite the summaries."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/rl")
    args = parser.parse_args()
    out_dir = Path(args.out)
    paths = sorted((out_dir / "q_table").glob("*.pkl.gz"))
    if not paths:
        parser.error(
            f"no .pkl.gz Q-tables in {out_dir / 'q_table'}; "
            "create them first with: uv run python src/q_sweep.py --configs 4:1",
        )
    # Keep rows whose table is not on this machine (tables are not in git).
    rows = {
        tuple(r[f] for f in [*KEY_FIELDS, "seed"]): r for r in read_seed_rows(out_dir)
    }
    for path in paths:
        meta, q_tables, _counts = load_q_table(path)
        row = seed_row(meta, q_tables)
        rows[tuple(row[f] for f in [*KEY_FIELDS, "seed"])] = row
        print(f"{path.name}: expected length {row['expected_length']:.3f}", flush=True)
    write_summaries(list(rows.values()), out_dir)
    print(f"done: {len(paths)} tables analysed, results in {out_dir}")


if __name__ == "__main__":
    main()
