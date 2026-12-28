"""Self-check: Q-table analysis and the Q-learning sweep."""

import csv
import subprocess
import sys
import tempfile
from math import isclose, sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_q_table import analyze, load_q_table, save_q_table
from game_theory import _core_rewards, build_core
from q_learning_wille import BalanceGame, evaluate, train
from sweep import MODES


def check(description: str, result: bool) -> None:
    """Print the outcome of one check and stop on failure."""
    print(f"[{'OK' if result else 'FAIL'}] {description}")
    assert result, description


def check_rewards() -> None:
    """Q-learning and the solver must play for the same rewards."""
    for n_coins, k in ((4, 1), (4, 2), (5, 2)):
        core = build_core(k, "ABCDE"[:n_coins])
        beliefs, node_belief = core["belief_states"], core["node_belief"]
        for mode in MODES:
            game = BalanceGame("ABCDE"[:n_coins], k, mode)
            rewards = _core_rewards(core, mode)
            same = all(
                isclose(
                    rewards[e],
                    game.reward(
                        beliefs[node_belief[node]],
                        beliefs[node_belief[core["edge_child"][e]]],
                    ),
                    abs_tol=1e-12,
                )
                for node in range(len(node_belief))
                for e in range(core["indptr"][node], core["indptr"][node + 1])
            )
            check(f"n={n_coins} k={k} {mode}: rewards equal the solver's", same)


def check_analysis() -> None:
    """Exact metrics must agree with simulated games and known answers."""
    game = BalanceGame("ABCD", 1, "identification")
    result = analyze(game, train(game, episodes=20_000))
    check(
        "4:1 identification: length 1.5, 50/50, nothing unvisited",
        isclose(result["expected_length"], 1.5)
        and isclose(result["p_player1_identifies"], 0.5)
        and result["p_reach_unvisited"] == 0.0,
    )
    n_games = 20_000
    for n_coins, k, mode, episodes in (
        (4, 2, "partial_identification", 20_000),
        (5, 2, "cumulative_ratio", 20_000),
        (6, 1, "information_gain", 300),
        (5, 2, "identification", 0),
        (4, 2, "identification", 0),
    ):
        game = BalanceGame("ABCDEF"[:n_coins], k, mode)
        q_tables = train(game, episodes=episodes)
        result = analyze(game, q_tables)
        pay, length = evaluate(game, q_tables, n=n_games)
        # Payoffs are at most 1, or log2(#scenarios) bits: a safe 5-sigma bound.
        tolerance = 5 * 4 / sqrt(n_games)
        check(
            f"n={n_coins} k={k} {mode} ({episodes} episodes): matches simulation "
            f"(length {result['expected_length']:.3f} vs {length:.3f}, "
            f"P(unvisited)={result['p_reach_unvisited']:.3f})",
            abs(result["expected_length"] - length) < tolerance
            and abs(result["expected_payoff_player1"] - pay[0]) < tolerance
            and abs(result["expected_payoff_player2"] - pay[1]) < tolerance,
        )
        total = (
            result["p_player1_identifies"]
            + result["p_player2_identifies"]
            + result["p_unresolved"]
        )
        check("  probabilities sum to 1", isclose(total, 1.0, abs_tol=1e-9))

    q_tables, counts = train(game, episodes=500, return_counts=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "table.pkl.gz"
        save_q_table(path, q_tables, counts, {"seed": 0})
        loaded = load_q_table(path)
    check(
        "saved tables load unchanged",
        loaded == ({"seed": 0}, [dict(q) for q in q_tables], [dict(n) for n in counts]),
    )


def check_sweep() -> None:
    """Run the real command: coverage, caching, retraining and timeouts."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)

        def sweep(*options: str) -> str:
            command = [sys.executable, str(Path(__file__).with_name("q_sweep.py"))]
            return subprocess.run(
                [*command, "--out", tmp, *options],
                check=True,
                capture_output=True,
                text=True,
            ).stdout

        def read(name: str) -> list[dict[str, str]]:
            with open(out / name, newline="") as f:
                return list(csv.DictReader(f))

        small = ("--configs", "4:1,4:2", "--seeds", "2", "--episodes", "500")
        sweep(*small)
        summary = read("summary_rl.csv")
        check(
            "one summary row per game and mode, averaged over the seeds",
            len(summary) == 2 * len(MODES) and {r["n_seeds"] for r in summary} == {"2"},
        )
        check("one row per seed", len(read("summary_by_seed.csv")) == 4 * len(MODES))
        files = list((out / "q_table").iterdir())
        check("a pickle and two CSVs per run", len(files) == 3 * 4 * len(MODES))
        check("second call is fully cached", "0 runs to do" in sweep(*small))

        (out / "summary_by_seed.csv").unlink()
        before = {f: f.stat().st_mtime_ns for f in files if f.suffix == ".gz"}
        sweep(*small)
        check(
            "lost summaries are rebuilt without retraining",
            read("summary_rl.csv") == summary
            and all(f.stat().st_mtime_ns == t for f, t in before.items()),
        )

        one = ("--configs", "4:1", "--modes", "identification", "--seeds", "1")
        check(
            "new episodes retrain",
            "1 runs to do" in sweep(*one, "--episodes", "600"),
        )
        text = sweep(*one, "--episodes", "50000000", "--timeout", "2")
        check(
            "timeout is recorded and the sweep ends",
            "timeout" in text and "done" in text,
        )
        text = sweep(*one, "--episodes", "700", "--csv-limit-mb", "0")
        check(
            "a CSV over the limit is skipped and its old version removed",
            "csv skipped" in text
            and not (out / "q_table/n4_k1_identification_s0_player1.csv").exists(),
        )


if __name__ == "__main__":
    parts = {"rewards": check_rewards, "analysis": check_analysis, "sweep": check_sweep}
    for part in sys.argv[1:] or parts:
        parts[part]()
    print("all checks passed")
