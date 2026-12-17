"""Two-player Q-learning (and an exact backward-induction check) for the
balance-puzzle Bayesian game defined in balance_puzzle.py.

Game model (matches build_extensive_form):
  * Nature draws the true counterfeit type uniformly from the initial belief.
  * Players alternate; each measurement may be used once per game.
  * A game ends when the belief is a singleton (identified) or when no unused
    measurement can still split the belief (converged, nobody identifies).
  * Information state = (belief, used measurements). The mover is fixed by
    the state: player 0 moves when len(used) is even.
  * The mover receives payoff(...) for the move; the opponent receives 0 for it.
"""

import csv
import random
import time
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
import numpy as np

from balance_puzzle import get_outcome, possible_measurements
from game_theory import payoff  # <- adjust to the file name of your payoff module


class BalanceGame:
    def __init__(self, coins=("A", "B", "C", "D"), counterfeit_count=1,
                 mode="identification"):
        self.coins = tuple(sorted(coins))
        self.counterfeit_count = counterfeit_count
        self.measurements = possible_measurements(self.coins)
        self.initial = tuple(combinations(self.coins, counterfeit_count))
        self.mode = mode
        self.groups = lru_cache(maxsize=None)(self._groups)

    def _groups(self, belief, a):
        """Posterior belief for each possible outcome of measurement a."""
        out = {}
        for t in belief:
            out.setdefault(get_outcome(self.measurements[a], t), []).append(t)
        return {o: tuple(ts) for o, ts in out.items()}

    def root(self):
        return (self.initial, frozenset())

    def actions(self, state):
        used = state[1]
        return [a for a in range(len(self.measurements)) if a not in used]

    def is_terminal(self, state):
        belief, used = state
        return len(belief) == 1 or not any(
            len(self.groups(belief, a)) > 1 for a in self.actions(state)
        )

    def reward(self, belief, posterior):
        return payoff(posterior, len(posterior) == 1, prior_belief=belief,
                      initial_belief=self.initial, mode=self.mode)

    def step(self, state, a, true_type):
        belief, used = state
        posterior = self.groups(belief, a)[get_outcome(self.measurements[a], true_type)]
        nxt = (posterior, used | {a})
        return nxt, self.reward(belief, posterior), self.is_terminal(nxt)


def _fmt_seconds(s):
    """Format a duration in seconds as e.g. '45s', '12m05s' or '3h07m'."""
    s = int(s)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m{s % 60:02d}s"
    return f"{s // 3600}h{s % 3600 // 60:02d}m"


def _argmax(values, actions):
    best = max(values(a) for a in actions)
    return random.choice([a for a in actions if values(a) == best])


def train(game, episodes=200_000, gamma=1.0, alpha_min=0.005,
          eps_start=1.0, eps_end=0.05, seed=0, on_move=None, progress=False):
    """Independent tabular Q-learning, one table per player.

    gamma is per ply: a player's bootstrap spans two plies (own move, then
    opponent's reply), so it is discounted by gamma**2. gamma=0 gives
    myopic players, gamma=1 gives undiscounted cumulative payoff.

    on_move: optional callback, called once per move as
    on_move(ep, player, state, action, explored, Q) before the move is played
    (explored = the action was the random epsilon choice). It must not change
    Q or use the `random` module, or training results will change. Used by
    q_convergence.py to measure how often optimal moves are played.

    progress: print elapsed time and estimated time left every 5 % of the
    episodes (the estimate assumes the remaining episodes run at the average
    speed so far).
    """
    random.seed(seed)
    Q = [defaultdict(float), defaultdict(float)]
    N = [defaultdict(int), defaultdict(int)]

    def update(i, key, target):
        N[i][key] += 1
        alpha = max(alpha_min, 1.0 / N[i][key])
        Q[i][key] += alpha * (target - Q[i][key])

    t0 = time.perf_counter()
    report_every = max(1, episodes // 20)
    for ep in range(episodes):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * ep / (0.8 * episodes))
        if progress and ep and ep % report_every == 0:
            elapsed = time.perf_counter() - t0
            left = elapsed / ep * (episodes - ep)
            print(f"train: episode {ep}/{episodes} ({ep / episodes:.0%}), "
                  f"eps={eps:.3f}, elapsed {_fmt_seconds(elapsed)}, "
                  f"~{_fmt_seconds(left)} left", flush=True)
        true_type = random.choice(game.initial)
        state = game.root()
        pending = [None, None]  # per player: [(state, action), reward from own move]

        while True:
            p = len(state[1]) % 2
            acts = game.actions(state)
            if pending[p]:  # close this player's previous move with a bootstrap
                key, r = pending[p]
                update(p, key, r + gamma**2 * max(Q[p][(state, b)] for b in acts))
                pending[p] = None

            explored = random.random() < eps
            if explored:
                a = random.choice(acts)
            else:
                a = _argmax(lambda b: Q[p][(state, b)], acts)
            if on_move is not None:
                on_move(ep, p, state, a, explored, Q)

            nxt, r, done = game.step(state, a, true_type)
            if done:
                update(p, (state, a), r)
                if pending[1 - p]:
                    update(1 - p, *pending[1 - p])  # opponent's last move: no bootstrap
                break
            pending[p] = [(state, a), r]
            state = nxt

    if progress:
        print(f"train: done, {episodes} episodes in "
              f"{_fmt_seconds(time.perf_counter() - t0)}", flush=True)
    return Q


def solve_exact(game, gamma=1.0, progress=False):
    """Backward induction. Returns value(state) -> (vector of expected payoffs
    per player, list of optimal actions for the mover). Ties: lowest index
    is used for the continuation, all optimal actions are reported.

    The solve is lazy: it runs on the first call of value(), and later calls
    reuse the memo. progress: at most every 10 s print the number of states
    solved so far, and when solving the root, print after each first move.
    The time-left estimate at the root assumes every remaining first move
    takes as long as the average so far; it is rough, and usually too high,
    as later first moves reuse states that earlier ones already solved.
    """
    memo = {}
    t0 = time.perf_counter()
    last_report = t0

    def value(state):
        nonlocal last_report
        if state in memo:
            return memo[state]
        belief, used = state
        m = len(used) % 2
        best_vec, best_acts = None, []
        actions = game.actions(state)
        for i, a in enumerate(actions, 1):
            vec = [0.0, 0.0]
            for post in game.groups(belief, a).values():
                pr = len(post) / len(belief)
                nxt = (post, used | {a})
                cont = [0.0, 0.0] if game.is_terminal(nxt) else value(nxt)[0]
                vec[m] += pr * (game.reward(belief, post) + gamma * cont[m])
                vec[1 - m] += pr * gamma * cont[1 - m]
            if best_vec is None or vec[m] > best_vec[m] + 1e-12:
                best_vec, best_acts = vec, [a]
            elif abs(vec[m] - best_vec[m]) <= 1e-12:
                best_acts.append(a)
            if progress and not used:  # root: one line per first move
                elapsed = time.perf_counter() - t0
                left = elapsed / i * (len(actions) - i)
                print(f"solve_exact: first move {i}/{len(actions)} done, "
                      f"{len(memo)} states, elapsed {_fmt_seconds(elapsed)}, "
                      f"~{_fmt_seconds(left)} left (rough)", flush=True)
        memo[state] = (best_vec, best_acts)
        if progress and len(memo) % 1000 == 0:
            now = time.perf_counter()
            if now - last_report >= 10:
                last_report = now
                print(f"solve_exact: {len(memo)} states solved, "
                      f"{len(memo) / (now - t0):.0f} states/s, "
                      f"elapsed {_fmt_seconds(now - t0)}", flush=True)
        return memo[state]

    return value


def evaluate(game, Q, n=20_000, seed=1):
    """Greedy self-play: average total payoff per player and game length."""
    random.seed(seed)
    tot, length = [0.0, 0.0], 0
    for _ in range(n):
        true_type, state = random.choice(game.initial), game.root()
        while True:
            p = len(state[1]) % 2
            a = _argmax(lambda b: Q[p][(state, b)], game.actions(state))
            state, r, done = game.step(state, a, true_type)
            tot[p] += r
            length += 1
            if done:
                break
    return [t / n for t in tot], length / n


def name(game, a):
    left, right = game.measurements[a]
    return "".join(left) + " v " + "".join(right)

def export_q_tables(game, Q, prefix="q_table", meta=None):
    """Write one CSV per player: rows = information states (belief, used),
    columns = measurements. Only states where that player is the mover are
    listed. Blank cell = measurement already used (illegal) in that state."""
    names = [name(game, a) for a in range(len(game.measurements))]
    meta = meta or {}
    mode_text = {
        "identification": "identification (payoff 1 for making the measurement that identifies "
                          "the counterfeit(s), 0 otherwise)",
        "information_gain": "information_gain (payoff = realised information gain in bits of "
                            "each own measurement)",
        "cumulative_ratio": "cumulative_ratio (cumulative fraction of the initial entropy "
                            "resolved)",
    }.get(game.mode, game.mode)
    paths = []
    for p in (0, 1):
        states = sorted({s for (s, _) in Q[p]},
                        key=lambda s: (len(s[1]), len(s[0]), str(s)))
        path = f"{prefix}_player{p + 1}.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            parity = "an even" if p == 0 else "an odd"
            header = [
                f"P {p + 1}, Coins: {len(game.coins)} ({', '.join(game.coins)}), Counterfeits: {game.counterfeit_count}, Game type: {game.mode}",
            ]
            for line in header:
                f.write(f"# {line}\n")
            w.writerow(["belief", "used_measurements", *names, "best_action"])
            for s in states:
                belief, used = s
                acts = game.actions(s)
                row = [Q[p][(s, a)] if a in acts else "" for a in range(len(names))]
                best = max(acts, key=lambda a: Q[p][(s, a)])
                w.writerow([
                    " ".join("".join(t) for t in belief),
                    "; ".join(names[a] for a in sorted(used)) or "-",
                    *(f"{v:.4f}" if v != "" else "" for v in row),
                    names[best],
                ])
        paths.append(path)
    return paths



if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "identification"
    gamma = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    episodes = int(sys.argv[4]) if len(sys.argv) > 4 else 100_000
    game = BalanceGame(counterfeit_count=k, mode=mode)
    Q = train(game, episodes=episodes, gamma=gamma)
    exact = solve_exact(game, gamma)

    root = game.root()
    vec, best = exact(root)
    print(f"mode={mode} gamma={gamma}")
    print(f"exact root value (P1, P2): {vec[0]:.3f}, {vec[1]:.3f}; "
          f"optimal first moves: {[name(game, a) for a in best]}")
    print("root Q-values (P1):")
    for a in game.actions(root):
        print(f"  {name(game, a):12s} Q={Q[0][(root, a)]:.3f}")
    print("greedy self-play (avg payoff P1, P2; avg length):", evaluate(game, Q))
    print("wrote:", export_q_tables(
        game, Q, prefix=f"q_table_{mode}_k{k}_gamma{gamma:g}",
        meta={"Training": f"{episodes} episodes, gamma={gamma:g} (per ply)"}))