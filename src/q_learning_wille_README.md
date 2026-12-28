# Two-Player Q-Learning for the Balance-Puzzle Bayesian Game

This script trains two independent tabular Q-learning agents to play the balance-puzzle game defined in `balance_puzzle.py`. It also contains an exact backward-induction solver, which acts as a ground truth to compare the learned policies against, plus tools for evaluating the agents and exporting their Q-tables to CSV.

---

## 1. Game model

The code implements the following game (it matches `build_extensive_form` in `balance_puzzle.py`):

| Element | Description |
|---|---|
| **Nature** | Draws the true counterfeit type uniformly from the initial belief. For 4 coins and 1 counterfeit, the types are `(A,) (B,) (C,) (D,)`. |
| **Players** | Two players move alternately. Player 0 moves when `len(used)` is even, player 1 when it is odd, so the mover is fixed by the state. |
| **Moves** | Each move is a weighing (a "measurement"). A measurement can be used only once per game. |
| **Information state** | `(belief, used)`, where `belief` is a tuple of the counterfeit types still consistent with all outcomes so far, and `used` is a `frozenset` of measurement indices. |
| **Termination** | The game ends when the belief is a singleton (the counterfeit is *identified*) or when no unused measurement can still split the belief (*converged*, nobody identifies). |
| **Payoffs** | The mover receives `payoff(...)` for their move. The opponent receives 0 for that move. |

The belief is public: both players see every outcome, so they always share the same posterior. Only Nature knows the true type.

---

## 2. Dependencies

| Import | Provides |
|---|---|
| `balance_puzzle.get_outcome(measurement, true_type)` | Outcome of a weighing for a given counterfeit type. |
| `balance_puzzle.possible_measurements(coins)` | List of all legal weighings, each a `(left, right)` pair of coin tuples. |
| `game_theory.payoff(...)` | Reward function. The module name is a placeholder, so adjust the import to your own file. It is called as `payoff(posterior, identified, prior_belief=..., initial_belief=..., mode=...)`. |

Standard library: `csv`, `random`, `collections.defaultdict`, `functools.lru_cache`, `itertools.combinations`.

---

## 3. Class: `BalanceGame`

Wraps the rules of the game and exposes the interface the learner and the solver use.

### `__init__(coins=("A","B","C","D"), counterfeit_count=1, mode="identification")`
- Sorts the coins and builds `self.measurements` via `possible_measurements`.
- Builds `self.initial`, the set of all possible counterfeit types (`combinations(coins, counterfeit_count)`).
- Stores `mode`, which is passed through to `payoff`. Valid values are defined in your payoff module.
- Wraps `_groups` in an `lru_cache` so each `(belief, measurement)` partition is computed only once.

### `_groups(belief, a)`
Partitions `belief` by the outcome of measurement `a`. It returns a dict `{outcome: tuple_of_types}`. Each value is the posterior belief if that outcome is observed. It is the core information-update step of the game.

### `root()`
Returns the starting state: `(initial_belief, frozenset())`.

### `actions(state)`
Returns the indices of all measurements not yet in `used`.

### `is_terminal(state)`
Returns `True` if the belief has one type left or if no unused measurement produces more than one outcome group (no further information can be gained).

### `reward(belief, posterior)`
Calls `payoff` with the posterior, a flag for whether it is a singleton, the prior belief, the initial belief and the mode.

### `step(state, a, true_type)`
Simulates one move:
1. Looks up the outcome of measurement `a` under `true_type`.
2. Selects the matching posterior from `_groups`.
3. Builds the next state `(posterior, used | {a})`.

Returns `(next_state, reward, done)`.

---

## 4. Functions

### `_argmax(values, actions)`
Greedy action selection with **random tie-breaking**. `values` is a callable mapping an action to its value. This matters for untrained states, where all Q-values are 0.

### `train(game, episodes=200_000, gamma=1.0, alpha_min=0.005, eps_start=1.0, eps_end=0.05, seed=0)`
Runs **independent tabular Q-learning**, with one Q-table (`Q[0]`, `Q[1]`) per player. Keys are `(state, action)`.

**Learning-rate schedule.** Each `(state, action)` pair has a visit counter `N`, and `alpha = max(alpha_min, 1/N)`. This gives a sample-average update early on and a constant floor later.

**Exploration.** ε-greedy, decaying linearly from `eps_start` to `eps_end` over the first 80% of episodes, then held constant.

**Episode loop:**
1. Nature draws a `true_type`, and the state is reset to `root()`.
2. The mover `p = len(used) % 2` is identified.
3. If `p` has a **pending** transition (their previous move), it is closed now with a bootstrapped target: `r + gamma² · max_b Q[p][(state, b)]`. `gamma` is applied twice because between two of a player's own decisions there are two plies (their move and the opponent's reply).
4. `p` picks an action ε-greedily and the game steps forward.
5. If the game ended:
   - `p`'s final move is updated with just `r` (no bootstrap).
   - The opponent's pending move, if any, is also closed with its own reward only, with no bootstrap.
6. Otherwise `p`'s `(state, action)` and reward are stored as pending, and play continues.

`gamma=0` produces myopic players and `gamma=1` gives undiscounted cumulative payoff. The function returns `Q`, the list of two defaultdicts.

### `solve_exact(game, gamma=1.0)`
Computes the exact solution by **backward induction** (memoised recursion over states). It returns a function `value(state)` that gives `(vec, best_actions)`:

- `vec` is the vector of expected payoffs `[player 0, player 1]` from `state` under optimal play.
- `best_actions` is the list of all actions that maximise the mover's expected payoff.

For each candidate action it:
- iterates over the possible posteriors, each weighted by `len(post) / len(belief)` (the uniform prior over the current belief);
- gives the mover `reward + gamma · continuation[mover]`;
- gives the opponent `gamma · continuation[opponent]`;
- uses a tolerance of `1e-12` for tie detection.

All tied actions are *reported*. The *continuation value* uses the first (lowest-index) optimal action. This is the benchmark the learned policies should converge to.

### `evaluate(game, Q, n=20_000, seed=1)`
Plays `n` games with both agents acting **greedily** with respect to their Q-tables (random tie-breaking). Returns `([avg_payoff_P1, avg_payoff_P2], avg_game_length)`, where length is counted in plies (moves).

### `name(game, a)`
Returns a readable label for measurement `a`, e.g. `"AB v CD"`.

### `export_q_tables(game, Q, prefix="q_table")`
Writes one CSV per player: `{prefix}_player1.csv` and `{prefix}_player2.csv`. A prefix without a folder is written to `results/rl/q_table/`; a prefix with a folder is used as given. It returns the list of file paths.

| Column | Content |
|---|---|
| `belief` | The types in the belief, space-separated (e.g. `A B C D`). |
| `used_measurements` | Used measurements joined by `; `, or `-` if none. |
| one column per measurement | Q-value to 4 decimals. **Blank** means the measurement is already used (illegal). |
| `best_action` | Label of the legal action with the highest Q-value (first one on ties). |

Rows are sorted by number of used measurements, then belief size, then state string. Only states where that player is the mover appear.

---

## 5. Running the script

```bash
python <script_name>.py [mode] [gamma]
```

| Argument | Default | Meaning |
|---|---|---|
| `mode` | `identification` | Passed to `BalanceGame` and on to `payoff`. |
| `gamma` | `1.0` | Discount factor, used by both `train` and `solve_exact`. |

Example:

```bash
python <script_name>.py identification 0.9
```

**What `__main__` does:**
1. Builds the game (default 4 coins, 1 counterfeit) and trains with the default 200,000 episodes.
2. Solves the game exactly.
3. Prints the exact root value for both players and the optimal first moves.
4. Prints the learned root Q-values for player 1, which can be compared directly with the exact solution.
5. Prints the greedy self-play averages (payoffs and length).
6. Writes the CSVs as `q_table_{mode}_gamma{gamma}_player1.csv` and `..._player2.csv`.

---

## 6. Implementation notes

- **Independent learners.** Each agent treats the opponent as part of the environment, so learning is non-stationary. Convergence to the exact solution is expected in this small game but is not guaranteed in general.
- **Shared belief.** Because beliefs are public, the state does not include the true type. The true type is used only inside `step` to generate outcomes.
- **Sparse tables.** Only moves that were actually played have an entry in `Q`; reading uses `.get`, and a missing entry counts as 0. Exported CSVs still show legal but untried actions as `0.0000`.
- **Tie-breaking.** `_argmax` breaks ties randomly (training and evaluation), while `export_q_tables` picks the first maximum, and `solve_exact` continues with the lowest-index optimal action. Reported "best actions" may therefore differ between tools when values are tied.
- **Reproducibility.** `random.seed` is set in `train` (`seed=0`) and `evaluate` (`seed=1`).
- **Scale.** The number of states grows quickly with more coins or more counterfeits, since the table is indexed by `(belief, used)` and each measurement is a distinct action.