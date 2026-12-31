"""Sweep solver + policy evaluation over (coins, counterfeits, payoff mode).

Each configuration and payoff mode runs in a subprocess, optionally with a
timeout (none by default), so one infeasible cell cannot hang the sweep: its
status is recorded in
``manifest.csv`` and successful cells are aggregated into CSVs in
``results/sweep/`` after every cell. Re-running skips saved
``(configuration, mode)`` cells unless ``--force`` is given, so new payoff modes
only compute the missing cells.

Usage: python src/sweep.py [--timeout SECONDS] [--configs 4:1,7:2] [--force]
"""

import argparse
import csv
import pickle
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

MODES = ("identification", "information_gain", "cumulative_ratio", "partial_identification")
SUMMARY_FIELDS = [
    "n_coins",
    "counterfeit_count",
    "payoff_mode",
    "n_beliefs",
    "n_measurements",
    "n_nodes",
    "n_edges",
    "expected_length",
    "min_length",
    "max_length",
    "structural_max_depth",
    "p_player1_identifies",
    "p_player2_identifies",
    "p_unresolved",
    "expected_payoff_player1",
    "expected_payoff_player2",
    "payoff_share_player1",
    "payoff_share_player2",
]
LENGTH_FIELDS = ["n_coins", "counterfeit_count", "payoff_mode", "length", "probability"]
DEPTH_FIELDS = [
    "n_coins",
    "counterfeit_count",
    "payoff_mode",
    "depth",
    "pan_size",
    "probability",
    "reach_probability",
    "conditional_share",
]
MANIFEST_FIELDS = [
    "n_coins",
    "counterfeit_count",
    "payoff_mode",
    "status",
    "seconds",
    "note",
]


def run_worker(n_coins: int, k: int, mode: str, out_pickle: Path) -> None:
    """Build, solve and evaluate one configuration for one payoff mode."""
    from evaluation import evaluate_policy
    from game_theory import assign_payoffs, build_core, solve_extensive_form

    coins = tuple("ABCDEFGHIJ"[:n_coins])
    print("BUILD_START", flush=True)
    core = build_core(k, coins)
    print(
        f"BUILD_DONE beliefs={len(core['belief_states'])} "
        f"nodes={len(core['node_belief'])} edges={len(core['edge_child'])}",
        flush=True,
    )
    summary, lengths, by_depth = [], [], []
    assign_payoffs(core, mode=mode)
    _values, policy = solve_extensive_form(core)
    result = evaluate_policy(core, policy)
    base = {
        "n_coins": n_coins,
        "counterfeit_count": k,
        "payoff_mode": mode,
        "n_beliefs": len(core["belief_states"]),
        "n_measurements": len(core["measurements"]),
        "n_nodes": len(core["node_belief"]),
        "n_edges": len(core["edge_child"]),
    }
    summary.append({**base, **result["summary"]})
    lengths.extend(
        {**base, "length": d, "probability": p}
        for d, p in sorted(result["lengths"].items())
    )
    for (depth, pan), prob in sorted(result["by_depth"].items()):
        reach = result["reach"].get(depth, 0.0)
        by_depth.append(
            {
                **base,
                "depth": depth,
                "pan_size": pan,
                "probability": prob,
                "reach_probability": reach,
                "conditional_share": prob / reach if reach > 0 else 0.0,
            },
        )
    tmp = out_pickle.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump({"summary": summary, "lengths": lengths, "by_depth": by_depth}, f)
    tmp.rename(out_pickle)
    print("MODE_DONE", mode, flush=True)
    print("DONE", flush=True)


def aggregate(out_dir: Path, manifest: dict) -> None:
    """Rewrite the CSVs in ``out_dir`` from all saved raw pickles."""
    summary, lengths, by_depth = [], [], []
    for pickle_path in sorted((out_dir / "raw").glob("*.pkl")):
        with open(pickle_path, "rb") as f:
            data = pickle.load(f)
        summary.extend(data["summary"])
        lengths.extend(data["lengths"])
        by_depth.extend(data["by_depth"])
    key = lambda r: (r["n_coins"], r["counterfeit_count"], r["payoff_mode"])
    summary.sort(key=key)
    lengths.sort(key=lambda r: (*key(r), r["length"]))
    by_depth.sort(key=lambda r: (*key(r), r["depth"], r["pan_size"]))
    for filename, rows, fields in [
        ("summary_bi.csv", summary, SUMMARY_FIELDS),
        ("length_distribution.csv", lengths, LENGTH_FIELDS),
        ("measurements_by_depth.csv", by_depth, DEPTH_FIELDS),
    ]:
        with open(out_dir / filename, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    with open(out_dir / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for row_key in sorted(manifest):
            writer.writerow(manifest[row_key])


def parse_configs(text: str | None) -> list[tuple[int, int]]:
    """Parse ``n:k,n:k`` pairs, or default to n=4..9 k=1,2 except (9,2), plus (6,3), (7,3)."""
    if text:
        configs = []
        for pair in text.split(","):
            if pair.strip():
                n_text, k_text = pair.split(":")
                configs.append((int(n_text), int(k_text)))
        return configs
    configs = [
        (n, k)
        for n in range(4, 10)
        for k in (1, 2)
        if (n, k) != (9, 2)
    ]
    return sorted(configs + [(6, 3), (7, 3)])


def main() -> None:
    """Run the sweep (or one worker subprocess with ``--worker``)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=float, default=None)
    parser.add_argument("--configs", default=None)
    parser.add_argument("--out", default="results/sweep")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--worker", nargs=4, metavar=("N", "K", "MODE", "PICKLE"))
    args = parser.parse_args()

    if args.worker:
        run_worker(
            int(args.worker[0]),
            int(args.worker[1]),
            args.worker[2],
            Path(args.worker[3]),
        )
        return

    # Workers always run under the project venv, even if this script was
    # launched with a different interpreter.
    venv_python = Path(__file__).resolve().parent.parent / ".venv" / "bin" / "python"
    worker_python = str(venv_python) if venv_python.exists() else sys.executable

    out_dir = Path(args.out)
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    manifest: dict[tuple[int, int, str], dict] = {}
    manifest_path = out_dir / "manifest.csv"
    if manifest_path.exists() and not args.force:
        with open(manifest_path, newline="") as f:
            for row in csv.DictReader(f):
                if row.get("payoff_mode") is None:
                    continue
                manifest[
                    (
                        int(row["n_coins"]),
                        int(row["counterfeit_count"]),
                        row["payoff_mode"],
                    )
                ] = row

    for n_coins, k in parse_configs(args.configs):
        for mode in MODES:
            pickle_path = out_dir / "raw" / f"n{n_coins}_k{k}_{mode}.pkl"
            if pickle_path.exists() and not args.force:
                print(f"n={n_coins} k={k} mode={mode} cached", flush=True)
                continue
            timeout_text = (
                "no timeout" if args.timeout is None else f"timeout {args.timeout:g}s"
            )
            print(
                f"n={n_coins} k={k} mode={mode} running ({timeout_text})...",
                flush=True,
            )
            start = time.perf_counter()
            status, note = "failed", ""
            try:
                proc = subprocess.run(
                    [
                        worker_python,
                        str(Path(__file__).resolve()),
                        "--worker",
                        str(n_coins),
                        str(k),
                        mode,
                        str(pickle_path),
                    ],
                    check=False,
                    timeout=args.timeout,
                    capture_output=True,
                    text=True,
                )
                elapsed = time.perf_counter() - start
                lines = (proc.stdout or "").strip().splitlines()
                if proc.returncode == 0 and pickle_path.exists():
                    status, note = "ok", lines[-2] if len(lines) > 1 else ""
                else:
                    tail = (proc.stderr or proc.stdout or "").strip().splitlines()
                    note = tail[-1][:200] if tail else f"exit {proc.returncode}"
            except subprocess.TimeoutExpired as exc:
                elapsed = time.perf_counter() - start
                status = "timeout"
                out = (
                    exc.stdout.decode()
                    if isinstance(exc.stdout, bytes)
                    else (exc.stdout or "")
                )
                lines = out.strip().splitlines()
                note = lines[-1][:200] if lines else "no output"
            manifest[(n_coins, k, mode)] = {
                "n_coins": n_coins,
                "counterfeit_count": k,
                "payoff_mode": mode,
                "status": status,
                "seconds": round(elapsed, 2),
                "note": note,
            }
            aggregate(out_dir, manifest)
            print(
                f"n={n_coins} k={k} mode={mode} {status} "
                f"in {elapsed:.1f}s ({note})",
                flush=True,
            )
    aggregate(out_dir, manifest)
    print(f"done: results in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
