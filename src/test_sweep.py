"""Self-check: sweep caches and re-runs results per (config, payoff mode)."""

import csv
import pickle
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep


def check(description: str, result: bool) -> None:
    """Print a pass/fail line."""
    print(f"[{'OK' if result else 'FAIL'}] {description}")


def fake_data(n_coins: int, k: int, mode: str) -> dict:
    """Build a minimal saved worker result."""
    return {
        "summary": [
            {
                "n_coins": n_coins,
                "counterfeit_count": k,
                "payoff_mode": mode,
            },
        ],
        "lengths": [],
        "by_depth": [],
    }


with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp)
    raw = out / "raw"
    raw.mkdir()
    old_modes = sweep.MODES[:-1]
    for mode in old_modes:
        with open(raw / f"n4_k1_{mode}.pkl", "wb") as f:
            pickle.dump(fake_data(4, 1, mode), f)
    with open(out / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=sweep.MANIFEST_FIELDS)
        writer.writeheader()
        for mode in old_modes:
            writer.writerow(
                {
                    "n_coins": 4,
                    "counterfeit_count": 1,
                    "payoff_mode": mode,
                    "status": "ok",
                    "seconds": 1.0,
                    "note": "old",
                },
            )

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
        """Record the worker call and save its fake pickle."""
        calls.append(cmd)
        n_coins, k, mode, pickle_path = int(cmd[3]), int(cmd[4]), cmd[5], cmd[6]
        with open(pickle_path, "wb") as f:
            pickle.dump(fake_data(n_coins, k, mode), f)
        return SimpleNamespace(
            returncode=0,
            stdout="BUILD_START\nMODE_DONE x\nDONE\n",
            stderr="",
        )

    original_run, original_argv = sweep.subprocess.run, sys.argv
    sweep.subprocess.run = fake_run
    try:
        sys.argv = ["sweep.py", "--configs", "4:1", "--out", str(out)]
        sweep.main()
        check(
            "only the missing mode is computed",
            [cmd[5] for cmd in calls] == [sweep.MODES[-1]],
        )
        with open(out / "manifest.csv", newline="") as f:
            modes = {row["payoff_mode"] for row in csv.DictReader(f)}
        check("manifest covers all modes", modes == set(sweep.MODES))

        calls.clear()
        sweep.main()
        check("second run skips every saved mode", calls == [])
    finally:
        sweep.subprocess.run = original_run
        sys.argv = original_argv
