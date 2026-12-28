"""Q-learning sweep over (coins, counterfeits, payoff mode, seed).

The counterpart of ``sweep.py``: every run trains both players in its own
subprocess with a time and memory limit, saves the Q-tables in
``<out>/q_table`` and analyses them with ``analyze_q_table``. The summaries
and ``manifest.csv`` in ``<out>`` are updated after every run. Runs already
saved with the same episodes and gamma are skipped unless ``--force`` is given.

Usage: python src/q_sweep.py [--configs 4:1,7:2] [--jobs 2] [--force]
"""

import argparse
import csv
import json
import os
import resource
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_q_table import (
    load_q_table,
    read_seed_rows,
    save_q_table,
    seed_row,
    write_csv,
    write_summaries,
)
from q_learning_wille import BalanceGame, export_q_tables, train
from sweep import MODES, parse_configs

# The games the backward-induction sweep could solve.
DEFAULT_CONFIGS = "4:1,4:2,5:1,5:2,6:1,6:2,6:3,7:1,7:2,7:3,8:1,9:1"
COINS = "ABCDEFGHIJ"
EPISODES = {
    4: 100_000,
    5: 200_000,
    6: 300_000,
    7: 500_000,
    8: 750_000,
    9: 1_000_000,
}
MANIFEST_FIELDS = [
    "n_coins",
    "counterfeit_count",
    "payoff_mode",
    "seed",
    "status",
    "seconds",
    "note",
]
type RunKey = tuple[int, int, str, int]


def default_episodes(n_coins: int) -> int:
    """Training budget for a game size (clamped to the table's range)."""
    return EPISODES[min(max(n_coins, min(EPISODES)), max(EPISODES))]


def default_gamma(mode: str) -> float:
    """Return the gamma that matches the objective ``sweep.py`` solves.

    There ``information_gain`` players maximise their immediate gain and all
    others their undiscounted total payoff.
    """
    return 0.0 if mode == "information_gain" else 1.0


def run_name(key: RunKey) -> str:
    """File stem of a run, e.g. ``n4_k1_identification_s0``."""
    n_coins, k, mode, seed = key
    return f"n{n_coins}_k{k}_{mode}_s{seed}"


def write_readable_csv(
    game: BalanceGame,
    q_tables: list,
    prefix: Path,
    limit_mb: float,
) -> str:
    """Export the tables as CSV unless too large; returns a note if skipped."""
    for player in (1, 2):  # never leave a CSV from an earlier training
        Path(f"{prefix}_player{player}.csv").unlink(missing_ok=True)
    states = [{state for state, _ in q_table} for q_table in q_tables]
    width = 7 * len(game.measurements)  # "0.1234," per weighing
    name_length = 2 * len(game.coins) + 5
    size_mb = (
        sum(width + name_length * len(used) for s in states for _, used in s) / 1e6
    )
    if size_mb > limit_mb:
        return f"csv skipped (about {size_mb:.0f} MB)"
    export_q_tables(game, q_tables, prefix=str(prefix))
    return ""


def run_worker(spec: dict[str, Any]) -> None:
    """Train (or reload), save and analyse one run; prints the row as JSON."""
    limit = int(spec["memory_gb"] * 1024**3)
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    coins = tuple(COINS[: spec["n_coins"]])
    meta = {
        "coins": coins,
        "counterfeit_count": spec["counterfeit_count"],
        "mode": spec["mode"],
        "gamma": spec["gamma"],
        "episodes": spec["episodes"],
        "seed": spec["seed"],
    }
    game = BalanceGame(coins, meta["counterfeit_count"], meta["mode"])
    prefix = Path(spec["prefix"])
    path = Path(f"{prefix}.pkl.gz")

    q_tables = None
    if path.exists() and not spec["force"]:
        saved, tables, _counts = load_q_table(path)
        if saved == meta:
            q_tables = tables
    if q_tables is None:
        q_tables, counts = train(
            game,
            episodes=meta["episodes"],
            gamma=meta["gamma"],
            seed=meta["seed"],
            return_counts=True,
        )
        save_q_table(path, q_tables, counts, meta)
        del counts
    row = seed_row(meta, q_tables)
    note = write_readable_csv(game, q_tables, prefix, spec["csv_limit_mb"])
    print(json.dumps({"row": row, "note": note}), flush=True)


def execute(
    spec: dict[str, Any],
    timeout: float,
) -> tuple[str, float, str, dict | None]:
    """Run one worker subprocess: ``(status, seconds, note, summary row)``."""
    start = time.perf_counter()
    try:
        proc = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                json.dumps(spec),
            ],
            check=False,
            timeout=timeout,
            capture_output=True,
            text=True,
            # One thread each: threads reserve address space, which is limited.
            env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
        )
    except subprocess.TimeoutExpired:
        return "timeout", time.perf_counter() - start, f"over {timeout:g}s", None
    seconds = time.perf_counter() - start
    if proc.returncode == 0:
        result = json.loads(proc.stdout.strip().splitlines()[-1])
        return "ok", seconds, result["note"], result["row"]
    tail = (proc.stderr or proc.stdout or "").strip().splitlines()
    note = tail[-1][:200] if tail else f"exit {proc.returncode}"
    return "failed", seconds, note, None


def read_manifest(path: Path) -> dict[RunKey, dict]:
    """Read ``manifest.csv``, keyed by run (empty if missing)."""
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {
            (
                int(r["n_coins"]),
                int(r["counterfeit_count"]),
                r["payoff_mode"],
                int(r["seed"]),
            ): r
            for r in csv.DictReader(f)
        }


def main() -> None:
    """Run the sweep (or one worker subprocess with ``--worker``)."""
    parser = argparse.ArgumentParser(
        description="Train and analyse Q-learning players for many games.",
    )
    add = parser.add_argument
    add("--configs", default=DEFAULT_CONFIGS, help="coins:counterfeits pairs")
    add("--modes", default=",".join(MODES), help="payoff modes, comma separated")
    add("--seeds", type=int, default=5, help="runs per game and mode (seeds 0..n-1)")
    add("--episodes", type=int, help="training games (default: by number of coins)")
    add("--gamma", type=float, help="default: 0 for information_gain, else 1")
    add("--timeout", type=float, default=3600, help="seconds per run")
    add("--jobs", type=int, default=2, help="runs at the same time")
    add("--memory-gb", type=float, default=2.0, help="memory limit per run")
    add("--csv-limit-mb", type=float, default=200, help="skip larger CSV exports")
    add("--out", default="results/rl")
    add("--force", action="store_true", help="retrain saved runs")
    add("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        run_worker(json.loads(args.worker))
        return

    configs = parse_configs(args.configs)
    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    for n_coins, k in configs:
        if not (2 <= n_coins <= len(COINS) and 1 <= k < n_coins):
            parser.error(f"invalid config {n_coins}:{k}")
    if unknown := set(modes) - set(MODES):
        parser.error(f"unknown modes {sorted(unknown)}, choose from {MODES}")
    if min(args.seeds, args.jobs) < 1 or (args.episodes or 1) < 1:
        parser.error("--seeds, --jobs and --episodes must be at least 1")

    out_dir = Path(args.out)
    table_dir = out_dir / "q_table"
    table_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(out_dir / "manifest.csv")
    rows: dict[RunKey, dict] = {
        (r["n_coins"], r["counterfeit_count"], r["payoff_mode"], r["seed"]): r
        for r in read_seed_rows(out_dir)
    }

    pending: list[tuple[RunKey, dict[str, Any]]] = []
    keys = dict.fromkeys(
        (n, k, mode, seed)
        for n, k in configs
        for mode in modes
        for seed in range(args.seeds)
    )
    for key in keys:
        n_coins, k, mode, seed = key
        episodes = args.episodes or default_episodes(n_coins)
        gamma = default_gamma(mode) if args.gamma is None else args.gamma
        prefix = table_dir / run_name(key)
        row = rows.get(key)
        if (
            not args.force
            and row is not None
            and (row["episodes"], row["gamma"]) == (episodes, gamma)
            and Path(f"{prefix}.pkl.gz").exists()
        ):
            print(f"{run_name(key)} cached", flush=True)
            continue
        spec = {
            "n_coins": n_coins,
            "counterfeit_count": k,
            "mode": mode,
            "seed": seed,
            "episodes": episodes,
            "gamma": gamma,
            "prefix": str(prefix),
            "force": args.force,
            "memory_gb": args.memory_gb,
            "csv_limit_mb": args.csv_limit_mb,
        }
        pending.append((key, spec))

    print(f"{len(pending)} runs to do, {args.jobs} at a time", flush=True)
    pool = ThreadPoolExecutor(max_workers=args.jobs)
    try:
        futures = {
            pool.submit(execute, spec, args.timeout): key for key, spec in pending
        }
        for done, future in enumerate(as_completed(futures), start=1):
            key = futures[future]
            status, seconds, note, row = future.result()
            if row is not None:
                rows[key] = row
            manifest[key] = dict(
                zip(
                    MANIFEST_FIELDS,
                    [*key, status, round(seconds, 2), note],
                    strict=True,
                ),
            )
            write_summaries(list(rows.values()), out_dir)
            write_csv(
                out_dir / "manifest.csv",
                [manifest[k] for k in sorted(manifest)],
                MANIFEST_FIELDS,
            )
            print(
                f"[{done}/{len(pending)}] {run_name(key)} {status} in {seconds:.1f}s"
                + (f" ({note})" if note else ""),
                flush=True,
            )
    finally:
        pool.shutdown(cancel_futures=True)
    print(f"done: results in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
