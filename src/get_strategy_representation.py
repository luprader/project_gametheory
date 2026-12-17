"""Extract the greedy strategy from a pair of exported Q-tables.

The strategy describes one game for both players (player 1 moves at even
depths, player 2 at odd depths). It is a list with one string per depth; the
string for depth ``d`` has ``3**d`` slots, one per outcome history
``(o_1, ..., o_d)`` with each ``o_i`` in ``(-1, 0, +1)``, ordered
lexicographically with the first outcome as the most significant digit. For
example, depth 1 is ``[move after -1, move after 0, move after +1]``.

Every slot has the same width: the number of digits in the number of
measurements (1 for 4 coins with 9 measurements, 2 for 6 coins with 70), so
a depth string has ``3**d * width`` characters. A slot holds the 1-based,
zero-padded measurement number (the column order of the CSV, i.e.
``possible_measurements`` order). All zeros means there is no move in that
slot: the game has already ended (identified or no informative measurement
left) or that outcome history is impossible. All ``?`` means the state is
reachable but missing from the Q-table (never visited in training). The list
ends at the last depth where some move is made.

Set ``PLAYER1_FILE`` / ``PLAYER2_FILE`` below (paths relative to this file);
the game (coins, counterfeit count, game type) is read from the CSV headers.
"""

import csv
import re
import sys
from itertools import combinations
from pathlib import Path

from balance_puzzle import Type, get_outcome, possible_measurements

PLAYER1_FILE = "q_table_information_gain_gamma0.5_player1.csv"
PLAYER2_FILE = "q_table_information_gain_gamma0.5_player2.csv"

OUTCOMES = (-1, 0, 1)

HEADER_PATTERN = re.compile(
    r"#\s*P\s*(?P<player>\d+),\s*Coins:\s*\d+\s*\((?P<coins>[^)]*)\),\s*"
    r"Counterfeits:\s*(?P<count>\d+),\s*Game type:\s*(?P<mode>\S+)",
)

type State = tuple[frozenset[Type], frozenset[int]]
type Context = tuple[tuple[str, ...], int, str]


def measurement_name(measurement: tuple[tuple[str, ...], tuple[str, ...]]) -> str:
    """Return the CSV column name of a measurement, e.g. ``AB v CD``."""
    left, right = measurement
    return "".join(left) + " v " + "".join(right)


def read_q_table(path: Path) -> tuple[int, Context, dict[State, int]]:
    """Read one exported Q-table.

    Returns:
        The player number from the header, the game context
        ``(coins, counterfeit count, mode)``, and a map from information state
        ``(belief, used measurement indices)`` to the 0-based best action.

    Raises:
        ValueError: If the header or the measurement columns do not match the
            game described by the header.

    """
    with path.open(newline="") as f:
        header = f.readline().strip()
        match = HEADER_PATTERN.match(header)
        if match is None:
            msg = f"{path.name}: cannot parse header {header!r}"
            raise ValueError(msg)
        coins = tuple(sorted(c.strip() for c in match["coins"].split(",")))
        context = (coins, int(match["count"]), match["mode"])

        names = [measurement_name(m) for m in possible_measurements(coins)]
        index = {name: i for i, name in enumerate(names)}
        reader = csv.reader(f)
        columns = next(reader)
        if columns[2:-1] != names:
            msg = f"{path.name}: measurement columns do not match coins {coins}"
            raise ValueError(msg)

        policy: dict[State, int] = {}
        for row in reader:
            if not row:
                continue
            belief = frozenset(tuple(t) for t in row[0].split())
            used = frozenset(
                index[u.strip()] for u in row[1].split(";") if u.strip() != "-"
            )
            policy[(belief, used)] = index[row[-1]]
    return int(match["player"]), context, policy


def slot_width(coins: tuple[str, ...]) -> int:
    """Return the number of characters per slot for a game with these coins."""
    return len(str(len(possible_measurements(coins))))


def partition(
    belief: frozenset[Type],
    measurement: tuple[tuple[str, ...], tuple[str, ...]],
) -> dict[int, frozenset[Type]]:
    """Group the types in a belief by the outcome of a measurement."""
    groups: dict[int, set[Type]] = {}
    for t in belief:
        groups.setdefault(get_outcome(measurement, t), set()).add(t)
    return {o: frozenset(g) for o, g in groups.items()}


def strategy_representation(
    context: Context,
    policies: tuple[dict[State, int], dict[State, int]],
) -> list[str]:
    """Build the per-depth strategy strings by following the greedy policies."""
    coins, counterfeit_count, _ = context
    measurements = possible_measurements(coins)
    width = slot_width(coins)
    no_move, missing = "0" * width, "?" * width

    def is_terminal(state: State) -> bool:
        belief, used = state
        return len(belief) == 1 or not any(
            len(partition(belief, m)) > 1
            for i, m in enumerate(measurements)
            if i not in used
        )

    root: State = (frozenset(combinations(coins, counterfeit_count)), frozenset())
    level: list[State | None] = [root]
    strategy: list[str] = []
    depth = 0
    while any(s is not None for s in level):
        policy = policies[depth % 2]
        chars: list[str] = []
        next_level: list[State | None] = []
        for state in level:
            if state is None or is_terminal(state):
                chars.append(no_move)
                next_level.extend([None] * len(OUTCOMES))
                continue
            if state not in policy:
                chars.append(missing)
                next_level.extend([None] * len(OUTCOMES))
                continue
            belief, used = state
            action = policy[state]
            chars.append(f"{action + 1:0{width}d}")
            groups = partition(belief, measurements[action])
            next_level.extend(
                (groups[o], used | {action}) if o in groups else None for o in OUTCOMES
            )
        strategy.append("".join(chars))
        level = next_level
        depth += 1

    # A depth where every slot is no_move only says that the game is over.
    while len(strategy) > 1 and set(strategy[-1]) == {"0"}:
        strategy.pop()
    return strategy


def main() -> None:
    """Read both Q-tables and print the strategy representation."""
    here = Path(__file__).resolve().parent
    tables = [read_q_table(here / name) for name in (PLAYER1_FILE, PLAYER2_FILE)]
    (p1, context, policy1), (p2, context2, policy2) = tables
    if (p1, p2) != (1, 2):
        msg = f"expected files for players 1 and 2, got players {p1} and {p2}"
        raise ValueError(msg)
    if context != context2:
        msg = f"the two Q-tables describe different games: {context} vs {context2}"
        raise ValueError(msg)

    coins, counterfeit_count, mode = context
    strategy = strategy_representation(context, (policy1, policy2))
    measurements = possible_measurements(coins)
    width = slot_width(coins)

    print(
        f"Coins: {len(coins)} ({', '.join(coins)}); "
        f"counterfeits: {counterfeit_count}; game type: {mode}",
    )
    print(
        f"Measurements: {len(measurements)}; slot width: {width} "
        f"character{'s' if width > 1 else ''}",
    )
    for i, m in enumerate(measurements, start=1):
        print(f"  {i:0{width}d}: {measurement_name(m)}")
    print(f"  {'0' * width}: no move (game over or impossible outcome)")
    if any("?" in s for s in strategy):
        print(f"  {'?' * width}: state missing from the Q-table", file=sys.stderr)
    print("Strategy per depth (P1 at even depths, P2 at odd depths):")
    for depth, chars in enumerate(strategy):
        print(f"  depth {depth} (P{depth % 2 + 1}): {chars}")
    print(strategy)


if __name__ == "__main__":
    main()
