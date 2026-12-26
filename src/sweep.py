"""Sweep solver + policy evaluation over (coins, counterfeits, payoff mode).

Each configuration runs in a subprocess with a timeout, so one infeasible
cell cannot hang the sweep: its status is recorded in ``manifest.csv`` and
successful cells are aggregated into CSVs in ``results/sweep/`` after every
configuration. Re-running skips configurations with a saved pickle unless
``--force`` is given.

Usage: python src/sweep.py [--timeout 600] [--configs 4:1,7:2] [--force]
"""

import argparse
import csv
import pickle
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

MODES = ("identification", "information_gain", "cumulative_ratio")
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
MANIFEST_FIELDS = ["n_coins", "counterfeit_count", "status", "seconds", "note"]


def run_worker(n_coins: int, k: int, out_pickle: Path) -> None:
    """Build, solve and evaluate one configuration for all payoff modes."""
    from evaluation import evaluate_policy
    from game_theory import assign_payoffs, build_extensive_form, solve_extensive_form

    coins = tuple("ABCDEFGHIJ"[:n_coins])
    print("BUILD_START", flush=True)
    tree = build_extensive_form(k, coins)
    print(
        f"BUILD_DONE beliefs={len(tree.graph['belief_states'])} "
        f"nodes={len(tree)} edges={tree.number_of_edges()}",
        flush=True,
    )
    summary, lengths, by_depth = [], [], []
    for mode in MODES:
        assign_payoffs(tree, mode=mode)
        _values, policy = solve_extensive_form(tree)
        result = evaluate_policy(tree, policy)
        base = {
            "n_coins": n_coins,
            "counterfeit_count": k,
            "payoff_mode": mode,
            "n_beliefs": len(tree.graph["belief_states"]),
            "n_measurements": len(tree.graph["measurements"]),
            "n_nodes": len(tree),
            "n_edges": tree.number_of_edges(),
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
        print(f"MODE_DONE {mode}", flush=True)
    tmp = out_pickle.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump({"summary": summary, "lengths": lengths, "by_depth": by_depth}, f)
    tmp.rename(out_pickle)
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
        ("summary.csv", summary, SUMMARY_FIELDS),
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
    """Parse ``n:k,n:k`` pairs, or default to n=4..8, k at most n/2."""
    if text:
        configs = []
        for pair in text.split(","):
            if pair.strip():
                n_text, k_text = pair.split(":")
                configs.append((int(n_text), int(k_text)))
        return configs
    return [(n, k) for n in range(4, 9) for k in range(1, n // 2 + 1)]


def main() -> None:
    """Run the sweep (or one worker subprocess with ``--worker``)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--configs", default=None)
    parser.add_argument("--out", default="results/sweep")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--worker", nargs=3, metavar=("N", "K", "PICKLE"))
    args = parser.parse_args()

    if args.worker:
        run_worker(int(args.worker[0]), int(args.worker[1]), Path(args.worker[2]))
        return

    # Workers always run under the project venv, even if this script was
    # launched with a different interpreter.
    venv_python = Path(__file__).resolve().parent.parent / ".venv" / "bin" / "python"
    worker_python = str(venv_python) if venv_python.exists() else sys.executable

    out_dir = Path(args.out)
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    manifest: dict[tuple[int, int], dict] = {}
    manifest_path = out_dir / "manifest.csv"
    if manifest_path.exists() and not args.force:
        with open(manifest_path, newline="") as f:
            for row in csv.DictReader(f):
                manifest[(int(row["n_coins"]), int(row["counterfeit_count"]))] = row

    for n_coins, k in parse_configs(args.configs):
        pickle_path = out_dir / "raw" / f"n{n_coins}_k{k}.pkl"
        if pickle_path.exists() and not args.force:
            print(f"n={n_coins} k={k} cached", flush=True)
            continue
        print(f"n={n_coins} k={k} running (timeout {args.timeout:g}s)...", flush=True)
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
        manifest[(n_coins, k)] = {
            "n_coins": n_coins,
            "counterfeit_count": k,
            "status": status,
            "seconds": round(elapsed, 2),
            "note": note,
        }
        aggregate(out_dir, manifest)
        print(f"n={n_coins} k={k} {status} in {elapsed:.1f}s ({note})", flush=True)
    aggregate(out_dir, manifest)
    print(f"done: results in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
