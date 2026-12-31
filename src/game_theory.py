"""Type-specific extensive forms for the balance-puzzle Bayesian game."""

from array import array
from collections import deque
from collections.abc import Sequence
from itertools import combinations
from math import log2
from typing import Any, Literal, cast

import networkx as nx

from balance_puzzle import (
    BeliefState,
    Coin,
    CounterfeitType,
    Type,
    _outcome_masks,
    _outcome_table,
    entropy,
    possible_belief_states,
    possible_measurements,
)

type PayoffMode = Literal["identification", "information_gain", "cumulative_ratio", "partial_identification"]
type Core = dict[str, Any]


def _determined_counterfeits(belief: BeliefState) -> frozenset[Coin]:
    """Coins known to be counterfeit in every scenario of ``belief``."""
    if not belief:
        return frozenset()
    determined = set(belief[0])
    for scenario in belief[1:]:
        determined.intersection_update(scenario)
        if not determined:
            break
    return frozenset(determined)

__all__ = [
    "assign_payoffs",
    "build_core",
    "build_extensive_form",
    "payoff",
    "solve_extensive_form",
    "to_di_graph",
]


def build_core(counterfeit_count: int, coins: Sequence[Coin]) -> Core:
    """Build the compact core of the full Bayesian game (no DiGraph).

    Beliefs are int bitmasks over scenario indices, sorted by size then by
    scenario indices (so ``belief_index`` matches
    ``possible_belief_states``). Nodes ``(belief, depth)`` and per-measurement
    edges live in CSR ``array``s: ``indptr``/``edge_child``/``edge_meas``/
    ``edge_outcome``/``edge_prob``, with ``node_belief``/``node_depth``/
    ``converged`` per node. Pass availability uses the quotient
    ``n_measurements - depth - (#splitting) > 0``; no histories stored.
    """
    labels = tuple(sorted(coins))
    if not 1 <= counterfeit_count <= len(labels):
        msg = "counterfeit_count must be between 1 and number of coins"
        raise ValueError(msg)
    available = possible_measurements(labels)
    scenarios = tuple(combinations(labels, counterfeit_count))
    omasks = _outcome_masks(labels, scenarios, available)
    initial = (1 << len(scenarios)) - 1

    # Per-belief transitions, computed once per discovered belief.
    discovery = [initial]
    disc_id = {initial: 0}
    t_child: array[int] = array("i")
    t_meas: array[int] = array("h")
    t_out: array[int] = array("b")
    t_start = array("i", [0])
    t_end = array("i", [0])
    split = array("i", [0])
    stack = [initial]
    while stack:
        mask = stack.pop()
        bid = disc_id[mask]
        start = len(t_child)
        splitting = 0
        for mi, groups in enumerate(omasks):
            nonempty = 0
            for oi, omask in enumerate(groups):
                post = mask & omask
                if post:
                    nonempty += 1
                    cid = disc_id.get(post)
                    if cid is None:
                        cid = len(discovery)
                        disc_id[post] = cid
                        discovery.append(post)
                        t_start.append(0)
                        t_end.append(0)
                        split.append(0)
                        stack.append(post)
                    t_child.append(cid)
                    t_meas.append(mi)
                    t_out.append(oi - 1)
            if nonempty > 1:
                splitting += 1
        t_start[bid] = start
        t_end[bid] = len(t_child)
        split[bid] = splitting

    def idx_tuple(mask: int) -> tuple[int, ...]:
        result = []
        while mask:
            low = mask & -mask
            result.append(low.bit_length() - 1)
            mask ^= low
        return tuple(result)

    tuples = [idx_tuple(mask) for mask in discovery]
    order = sorted(range(len(discovery)), key=lambda d: (len(tuples[d]), tuples[d]))
    new_id = [0] * len(discovery)
    for nid, old in enumerate(order):
        new_id[old] = nid
    belief_masks = [discovery[d] for d in order]
    belief_sizes = [len(tuples[d]) for d in order]
    belief_states = [tuple(scenarios[i] for i in tuples[d]) for d in order]
    split_s = array("i", (split[d] for d in order))
    ts_s = array("i", (t_start[d] for d in order))
    te_s = array("i", (t_end[d] for d in order))
    t_child = array("i", (new_id[c] for c in t_child))
    root_belief = new_id[0]

    node_belief = array("i", [root_belief])
    node_depth = array("i", [0])
    converged = bytearray([0])
    node_id: dict[tuple[int, int], int] = {(root_belief, 0): 0}
    indptr = array("i", [0])
    e_child: array[int] = array("i")
    e_meas: array[int] = array("h")
    e_out: array[int] = array("b")
    e_prob: array[float] = array("d")
    nmeas = len(available)
    node = 0
    while node < len(node_belief):
        bid = int(node_belief[node])
        depth = int(node_depth[node])
        bsize = belief_sizes[bid]
        if bsize > 1:
            splitting = int(split_s[bid])
            if splitting == 0:
                converged[node] = 1
            else:
                passes_left = nmeas - depth - splitting
                i, end = int(ts_s[bid]), int(te_s[bid])
                while i < end:
                    meas = int(t_meas[i])
                    j = i + 1
                    while j < end and t_meas[j] == meas:
                        j += 1
                    if j - i == 1 and passes_left <= 0:
                        i = j
                        continue
                    for e in range(i, j):
                        cb = int(t_child[e])
                        key = (cb, depth + 1)
                        child = node_id.get(key)
                        if child is None:
                            child = len(node_belief)
                            node_id[key] = child
                            node_belief.append(cb)
                            node_depth.append(depth + 1)
                            converged.append(0)
                        e_child.append(child)
                        e_meas.append(meas)
                        e_out.append(int(t_out[e]))
                        e_prob.append(belief_sizes[cb] / bsize)
                    i = j
        indptr.append(len(e_child))
        node += 1
    return {
        "measurements": available,
        "belief_states": belief_states,
        "belief_masks": belief_masks,
        "belief_sizes": belief_sizes,
        "counterfeit_count": counterfeit_count,
        "node_belief": node_belief,
        "node_depth": node_depth,
        "converged": converged,
        "indptr": indptr,
        "edge_child": e_child,
        "edge_meas": e_meas,
        "edge_outcome": e_out,
        "edge_prob": e_prob,
        "root": 0,
        "payoff_mode": "identification",
    }


def to_di_graph(core: Core) -> nx.DiGraph:
    """Materialize a compact core as a DiGraph (for plotting/notebooks)."""
    measurements = core["measurements"]
    belief_states = core["belief_states"]
    sizes = core["belief_sizes"]
    graph = nx.DiGraph(model="balance-puzzle Bayesian game graph")
    graph.graph.update(
        counterfeit_type=None,
        counterfeit_count=core["counterfeit_count"],
        measurements=measurements,
        belief_states=belief_states,
        root=core["root"],
        core=core,
    )
    node_belief, node_depth = core["node_belief"], core["node_depth"]
    converged = core["converged"]
    for node in range(len(node_belief)):
        bid = int(node_belief[node])
        graph.add_node(
            node,
            belief_state=belief_states[bid],
            belief_index=bid,
            depth=int(node_depth[node]),
            identified=sizes[bid] == 1,
            converged=bool(converged[node]),
        )
    indptr, e_child = core["indptr"], core["edge_child"]
    e_meas, e_out, e_prob = core["edge_meas"], core["edge_outcome"], core["edge_prob"]
    merged: dict[tuple[int, int], list] = {}
    for src in range(len(node_belief)):
        for e in range(indptr[src], indptr[src + 1]):
            dst = int(e_child[e])
            entry = merged.get((src, dst))
            if entry is None:
                merged[(src, dst)] = [
                    [int(e_meas[e])],
                    [int(e_out[e])],
                    float(e_prob[e]),
                ]
            else:
                entry[0].append(int(e_meas[e]))
                entry[1].append(int(e_out[e]))
    for (src, dst), (indices, outcomes, probability) in merged.items():
        meas = [measurements[i] for i in indices]
        graph.add_edge(
            src,
            dst,
            measurement=meas[0] if len(meas) == 1 else meas,
            outcome=outcomes[0] if len(meas) == 1 else outcomes,
            probability=probability,
            measurement_indices=indices[0] if len(meas) == 1 else indices,
        )
    return graph


def _edge_rewards(core: Core, mode: PayoffMode) -> array[float]:
    """Per-CSR-edge rewards for ``mode``, derived from belief sizes."""
    sizes = core["belief_sizes"]
    node_belief = core["node_belief"]
    indptr, e_child = core["indptr"], core["edge_child"]
    ent = [log2(s) if s > 1 else 0.0 for s in sizes]
    h0 = ent[int(node_belief[core["root"]])]
    nb_ = len(sizes)
    cache: dict[int, float] = {}
    belief_states = core["belief_states"]
    determined: dict[int, frozenset[Coin]] = {}

    def determined_coin_set(bid: int) -> frozenset[Coin]:
        result = determined.get(bid)
        if result is None:
            result = _determined_counterfeits(belief_states[bid])
            determined[bid] = result
        return result

    rewards = array("d", bytes(8 * len(e_child)))
    for src in range(len(node_belief)):
        pb = int(node_belief[src])
        for e in range(indptr[src], indptr[src + 1]):
            cb = int(node_belief[int(e_child[e])])
            key = pb * nb_ + cb
            value = cache.get(key)
            if value is None:
                if mode == "identification":
                    value = 1.0 if sizes[cb] == 1 else 0.0
                elif mode == "partial_identification":
                    new_coins = determined_coin_set(cb) - determined_coin_set(pb)
                    value = 1.0 if new_coins else 0.0
                else:
                    drop = ent[pb] - ent[cb]
                    value = (
                        drop
                        if mode == "information_gain"
                        else (drop / h0 if h0 else 0.0)
                    )
                cache[key] = value
            rewards[e] = value
    return rewards


def _core_rewards(core: Core, mode: PayoffMode) -> array[float]:
    """Rewards for ``mode``, computed once and cached on the core."""
    if core.get("payoff_mode") == mode and "edge_reward" in core:
        return core["edge_reward"]
    rewards = _edge_rewards(core, mode)
    core["payoff_mode"] = mode
    core["edge_reward"] = rewards
    return rewards


def _solve_core_greedy(
    core: Core,
) -> tuple[
    dict[tuple[int, int], tuple[float, float]],
    dict[tuple[int, int], tuple[int, ...]],
]:
    """Greedy information-gain policy: maximize immediate expected gain.

    Immediate gain depends only on the belief, so the tied maximizers are
    computed once per belief (from one representative node; splitting
    measurements are available at every depth) instead of per node.
    Returned values are the expected payoffs *under that greedy policy*
    (uniform tie-breaking), by backward DP over tied actions only, with
    rewards derived from belief sizes on the fly (no reward array).
    """
    node_belief, node_depth = core["node_belief"], core["node_depth"]
    indptr = core["indptr"]
    e_child, e_meas, e_prob = core["edge_child"], core["edge_meas"], core["edge_prob"]
    sizes = core["belief_sizes"]
    ent = [log2(s) if s > 1 else 0.0 for s in sizes]

    representative: dict[int, int] = {}
    for p in range(len(node_belief)):
        representative.setdefault(int(node_belief[p]), p)
    tied_by_belief: dict[int, tuple[int, ...]] = {}
    for bid, rep in representative.items():
        gains: dict[int, float] = {}
        for e in range(indptr[rep], indptr[rep + 1]):
            rew = ent[bid] - ent[int(node_belief[int(e_child[e])])]
            meas = int(e_meas[e])
            gains[meas] = gains.get(meas, 0.0) + float(e_prob[e]) * rew
        if gains:
            best = max(gains.values())
            tied_by_belief[bid] = tuple(
                sorted(m for m, gain in gains.items() if gain >= best - 1e-12),
            )
        else:
            tied_by_belief[bid] = ()

    n = len(node_belief)
    node_values: list[tuple[float, float]] = [(0.0, 0.0)] * n
    values: dict[tuple[int, int], tuple[float, float]] = {}
    policy: dict[tuple[int, int], tuple[int, ...]] = {}
    for p in range(n - 1, -1, -1):
        bid = int(node_belief[p])
        tied = tied_by_belief[bid]
        best_value = (0.0, 0.0)
        present: list[int] = []
        if tied and indptr[p] < indptr[p + 1]:
            runs: list[tuple[int, int, int]] = []
            allowed = set(tied)
            i, end = int(indptr[p]), int(indptr[p + 1])
            while i < end:
                meas = int(e_meas[i])
                j = i + 1
                while j < end and e_meas[j] == meas:
                    j += 1
                if meas in allowed:
                    runs.append((meas, i, j))
                    present.append(meas)
                i = j
            if runs:
                mover = int(node_depth[p]) % 2
                own = other = 0.0
                weight = 1.0 / len(present)
                for _meas, i, j in runs:
                    for e in range(i, j):
                        child = int(e_child[e])
                        rew = ent[bid] - ent[int(node_belief[child])]
                        w = weight * float(e_prob[e])
                        cont = node_values[child]
                        own += w * (rew + cont[mover])
                        other += w * cont[1 - mover]
                best_value = (own, other) if mover == 0 else (other, own)
        node_values[p] = best_value
        key = (bid, int(node_depth[p]))
        values[key] = best_value
        policy[key] = tuple(sorted(present))
    return values, policy


def _solve_core(
    core: Core,
    mode: PayoffMode,
) -> tuple[
    dict[tuple[int, int], tuple[float, float]],
    dict[tuple[int, int], tuple[int, ...]],
]:
    """Solve the compact core: greedy for information_gain, else backward induction."""
    if mode == "information_gain":
        return _solve_core_greedy(core)
    node_belief, node_depth = core["node_belief"], core["node_depth"]
    indptr = core["indptr"]
    e_child, e_meas, e_prob = core["edge_child"], core["edge_meas"], core["edge_prob"]
    rewards = _core_rewards(core, mode)
    n = len(node_belief)
    node_values: list[tuple[float, float]] = [(0.0, 0.0)] * n
    values: dict[tuple[int, int], tuple[float, float]] = {}
    policy: dict[tuple[int, int], tuple[int, ...]] = {}
    for p in range(n - 1, -1, -1):
        mover = int(node_depth[p]) % 2
        best: float | None = None
        best_value = (0.0, 0.0)
        best_actions: list[int] = []
        evaluated: dict[tuple, tuple[float, float]] = {}
        items_by_meas: dict[int, list[tuple[int, float, float]]] = {}
        for e in range(indptr[p], indptr[p + 1]):
            items_by_meas.setdefault(int(e_meas[e]), []).append(
                (int(e_child[e]), float(e_prob[e]), float(rewards[e])),
            )
        for index, items in items_by_meas.items():
            signature = tuple(items)
            value = evaluated.get(signature)
            if value is None:
                own = other = 0.0
                for child, prob, rew in items:
                    cont = node_values[child]
                    own += prob * (rew + cont[mover])
                    other += prob * cont[1 - mover]
                value = (own, other) if mover == 0 else (other, own)
                evaluated[signature] = value
            if best is None or value[mover] > best + 1e-12:
                best, best_value, best_actions = value[mover], value, [index]
            elif value[mover] >= best - 1e-12:
                best_actions.append(index)
        node_values[p] = best_value
        key = (int(node_belief[p]), int(node_depth[p]))
        values[key] = best_value
        policy[key] = tuple(sorted(best_actions))
    return values, policy


def build_extensive_form(
    counterfeit_type: CounterfeitType | int,
    coins: Sequence[Coin],
) -> nx.DiGraph:
    """Build a measurement tree or full game graph for the balance puzzle.

    If ``counterfeit_type`` is an integer, builds the full Bayesian game graph
    for that many counterfeits. If ``counterfeit_type`` is a string or iterable
    of coin labels, builds the type-specific extensive form for that scenario;
    its only successor per measurement is the outcome group containing the
    true type.

    Nodes are merged by ``(belief_state, depth)`` (depth = number of
    measurements made), so a belief reached at different depths stays
    distinct -- the player to move is still determined by depth. No histories
    are stored: measurements splitting the belief are unused in every
    history reaching the node, and the count of unused non-splitting
    measurements is ``len(available) - depth - (#splitting)``, so pass edges
    (non-splitting measurements, labelled with all of them) exist iff that
    count is positive.

    Args:
        counterfeit_type: Number of counterfeit coins (int) or the counterfeit
            coin(s) as a string/iterable.
        coins: All coin labels.

    Returns:
        A DAG without payoff values. Its nodes include belief,
        depth, identification, and convergence attributes; full-game edges
        also carry transition probabilities. Call ``assign_payoffs`` to add
        or update node payoffs and edge rewards.

    """
    if isinstance(counterfeit_type, int):
        return to_di_graph(build_core(counterfeit_type, coins))
    labels = tuple(sorted(coins))
    available = possible_measurements(labels)

    # Resolve the two call shapes to (true type or None, counterfeit count).
    if isinstance(counterfeit_type, int):
        true_type: Type | None = None
        counterfeit_count = counterfeit_type
        if not 1 <= counterfeit_count <= len(labels):
            raise ValueError("counterfeit_count must be between 1 and number of coins")
    else:
        true_type = (
            (counterfeit_type,)
            if isinstance(counterfeit_type, str)
            else tuple(sorted(set(counterfeit_type)))
        )
        if not true_type:
            msg = "a counterfeit type must contain at least one coin"
            raise ValueError(msg)
        counterfeit_count = len(true_type)

    belief_states = possible_belief_states(labels, counterfeit_count)
    scenarios = tuple(combinations(labels, counterfeit_count))
    scenario_index = {scenario: i for i, scenario in enumerate(scenarios)}
    if true_type is not None and true_type not in scenario_index:
        msg = f"counterfeit type {true_type!r} is not a valid coin subset"
        raise ValueError(msg)
    idx_beliefs = [tuple(scenario_index[s] for s in belief) for belief in belief_states]
    belief_id = {belief: i for i, belief in enumerate(idx_beliefs)}
    outcomes = _outcome_table(labels, scenarios, available)
    true_idx = scenario_index[true_type] if true_type is not None else None
    initial_idx = tuple(range(len(scenarios)))

    part_cache: dict[
        tuple[tuple[int, ...], int],
        tuple[tuple[int, tuple[int, ...]], ...],
    ] = {}

    def partition(
        belief: tuple[int, ...],
        m_index: int,
    ) -> tuple[tuple[int, tuple[int, ...]], ...]:
        key = (belief, m_index)
        cached = part_cache.get(key)
        if cached is None:
            groups: dict[int, list[int]] = {}
            row = outcomes[m_index]
            for s in belief:
                groups.setdefault(row[s], []).append(s)
            cached = tuple((o, tuple(g)) for o, g in groups.items())
            part_cache[key] = cached
        return cached

    # Internal arrays, converted to a DiGraph once at the end. Node ids are
    # assigned breadth-first, so ids increase with depth (children > parents).
    #
    # No histories are tracked: a measurement that splits the current belief
    # cannot have been used before (its outcome would already be fixed), so
    # every splitting measurement is available at every history reaching
    # (belief, depth), and the number of unused non-splitting measurements
    # left is exactly len(available) - depth - (#splitting measurements).
    # Pass edges therefore exist iff that count is positive; their labels
    # list every non-splitting measurement (the specific ones available
    # depend on the history, but all lead to the same child node).
    node_belief: list[tuple[int, ...]] = [initial_idx]
    node_depth: list[int] = [0]
    converged: list[bool] = [False]
    node_id: dict[tuple[tuple[int, ...], int], int] = {(initial_idx, 0): 0}
    # (source, target) -> [measurement indices, outcomes, probability]
    edges: dict[tuple[int, int], list] = {}

    pending: deque[int] = deque([0])
    while pending:
        node = pending.popleft()
        belief = node_belief[node]
        depth = node_depth[node]
        if len(belief) == 1:
            continue

        groups_by_measurement = [
            partition(belief, m_index) for m_index in range(len(available))
        ]
        splitting = sum(len(groups) > 1 for groups in groups_by_measurement)
        if splitting == 0:
            converged[node] = True
            continue
        passes_left = len(available) - depth - splitting

        transitions: list[tuple[int, int, tuple[int, ...]]] = []
        for m_index, groups in enumerate(groups_by_measurement):
            if len(groups) == 1 and passes_left <= 0:
                continue  # non-splitting measurement, but none left unused
            if true_type is None:
                # Every outcome group, including the single group of a
                # non-splitting measurement (a pass to the same belief at
                # depth + 1); dropping it would remove legal trajectories.
                transitions.extend(
                    (m_index, outcome, posterior) for outcome, posterior in groups
                )
            else:
                assert true_idx is not None
                outcome = outcomes[m_index][true_idx]
                posterior = next(p for o, p in groups if o == outcome)
                transitions.append((m_index, outcome, posterior))

        for m_index, outcome, posterior in transitions:
            child_key = (posterior, depth + 1)
            child = node_id.get(child_key)
            if child is None:
                child = len(node_belief)
                node_id[child_key] = child
                node_belief.append(posterior)
                node_depth.append(depth + 1)
                converged.append(False)
                pending.append(child)

            edge = edges.get((node, child))
            if edge is None:
                probability = (
                    len(posterior) / len(belief) if true_type is None else None
                )
                edges[(node, child)] = [[m_index], [outcome], probability]
            else:
                edge[0].append(m_index)
                edge[1].append(outcome)

    tree = nx.DiGraph(
        model=(
            "balance-puzzle Bayesian game graph"
            if true_type is None
            else "type-specific balance-puzzle extensive form"
        ),
    )
    tree.graph.update(
        counterfeit_type=true_type,
        counterfeit_count=counterfeit_count,
        measurements=available,
        belief_states=belief_states,
        root=0,
    )
    for node in range(len(node_belief)):
        bid = belief_id[node_belief[node]]
        tree.add_node(
            node,
            belief_state=belief_states[bid],
            belief_index=bid,
            depth=node_depth[node],
            identified=len(node_belief[node]) == 1,
            converged=converged[node],
        )
    for (source, target), (m_indices, edge_outcomes, probability) in edges.items():
        meas = [available[i] for i in m_indices]
        if true_type is None:
            tree.add_edge(
                source,
                target,
                measurement=meas[0] if len(meas) == 1 else meas,
                outcome=edge_outcomes[0] if len(meas) == 1 else edge_outcomes,
                probability=probability,
                measurement_indices=m_indices[0] if len(meas) == 1 else m_indices,
            )
        else:
            tree.add_edge(
                source,
                target,
                measurement=meas,
                outcome=edge_outcomes,
                measurement_indices=m_indices,
            )
    return tree


def assign_payoffs(
    game: Core | nx.DiGraph,
    *,
    mode: PayoffMode = "identification",
) -> None:
    """Assign or update payoffs for a compact core or a DiGraph.

    For a core this only records ``mode`` (rewards are derived on the fly
    by the solver/evaluator). For a DiGraph it also sets node ``payoff``
    and edge ``reward`` attributes, as before.

    Args:
        game: A core from ``build_core`` or a graph from
            ``build_extensive_form``.
        mode: Payoff scheme to use.

    """
    if isinstance(game, dict):
        game["payoff_mode"] = mode
        game.pop("edge_reward", None)
        return
    tree = game
    core = tree.graph.get("core")
    if core is not None:
        core["payoff_mode"] = mode
        core.pop("edge_reward", None)
    root = tree.graph["root"]
    initial_belief = tree.nodes[root]["belief_state"]
    tree.graph["payoff_mode"] = mode
    entropy_by_size: dict[int, float] = {}

    def entropy_of(belief: BeliefState) -> float:
        size = len(belief)
        value = entropy_by_size.get(size)
        if value is None:
            value = log2(size) if size > 1 else 0.0
            entropy_by_size[size] = value
        return value

    initial_entropy = entropy_of(initial_belief)

    def value(prior: BeliefState, belief: BeliefState, identified: bool) -> float:
        if mode == "identification":
            return 1.0 if identified else 0.0
        if mode == "partial_identification":
            return (
                1.0
                if _determined_counterfeits(belief) - _determined_counterfeits(prior)
                else 0.0
            )
        drop = entropy_of(prior) - entropy_of(belief)
        if mode == "information_gain":
            return drop
        return drop / initial_entropy if initial_entropy else 0.0

    for node in tree.nodes:
        attrs = tree.nodes[node]
        parent = next(tree.predecessors(node), None)
        prior_belief = (
            tree.nodes[parent]["belief_state"] if parent is not None else initial_belief
        )
        attrs["payoff"] = value(
            prior_belief,
            attrs["belief_state"],
            attrs["identified"],
        )

    for source, target, attrs in tree.edges(data=True):
        attrs["reward"] = value(
            tree.nodes[source]["belief_state"],
            tree.nodes[target]["belief_state"],
            tree.nodes[target]["identified"],
        )


def payoff(
    belief_state: BeliefState,
    identified: bool,
    *,
    prior_belief: BeliefState | None = None,
    initial_belief: BeliefState | None = None,
    mode: PayoffMode = "identification",
) -> float:
    """Return the payoff for reaching this belief state.

    Args:
        belief_state: The posterior belief state after the measurement.
        identified: Whether the counterfeit is uniquely identified.
        prior_belief: Belief state before the measurement (required for
            every mode except ``identification``).
        initial_belief: Belief state at the root of the tree (required for
            ``cumulative_ratio``).
        mode: Payoff scheme to use.

    Raises:
        ValueError: If a required belief state argument is missing.

    """
    if mode == "identification":
        return 1.0 if identified else 0.0

    if mode == "partial_identification":
        # Reward each move that newly pins down at least one counterfeit coin.
        if prior_belief is None:
            msg = "prior_belief is required for partial_identification payoff"
            raise ValueError(msg)
        return (
            1.0
            if _determined_counterfeits(belief_state)
            - _determined_counterfeits(prior_belief)
            else 0.0
        )

    if mode == "information_gain":
        if prior_belief is None:
            msg = "prior_belief is required for information_gain payoff"
            raise ValueError(msg)
        return entropy(prior_belief) - entropy(belief_state)

    # cumulative_ratio: this move's entropy drop as a fraction of the
    # root entropy. Summing a player's move rewards therefore gives the
    # fraction of the initial information supplied by that player.
    if prior_belief is None:
        msg = "prior_belief is required for cumulative_ratio payoff"
        raise ValueError(msg)
    if initial_belief is None:
        msg = "initial_belief is required for cumulative_ratio payoff"
        raise ValueError(msg)
    initial_entropy = entropy(initial_belief)
    if initial_entropy == 0.0:
        return 0.0
    return (entropy(prior_belief) - entropy(belief_state)) / initial_entropy


def solve_extensive_form(
    game: Core | nx.DiGraph,
    *,
    mode: PayoffMode | None = None,
) -> tuple[
    dict[tuple[int, int], tuple[float, float]],
    dict[tuple[int, int], tuple[int, ...]],
]:
    """Solve and return ``(values, policy)``.

    ``information_gain`` is greedy: each mover takes a measurement with
    maximal immediate expected entropy drop. The other modes use backward
    induction on cumulative payoff. Works directly on a compact core
    (``build_core``); a DiGraph carrying a core delegates to its core.
    ``mode`` defaults to the payoff mode recorded by ``assign_payoffs``
    (``identification`` if none). States are ``(belief_index, depth)``;
    policy values are tied 0-based measurement indices. Every measurement
    leaving a node is a legal move, including ones that do not split the
    belief (same belief at the next depth).
    """
    core: Core | None = None
    if isinstance(game, dict):
        core = game
    elif game.graph.get("core") is not None:
        core = game.graph["core"]
    if core is not None:
        resolved = mode or core.get("payoff_mode", "identification")
        return _solve_core(core, resolved)
    tree = cast(nx.DiGraph, game)
    if tree.graph.get("model") != "balance-puzzle Bayesian game graph":
        raise ValueError("tree must be a full Bayesian game graph")

    nodes = list(tree)
    position = {node: i for i, node in enumerate(nodes)}
    sizes: list[int] = []
    belief_indices: list[int] = []
    depths: list[int] = []
    belief_id: dict[tuple, int] | None = None
    for node in nodes:
        attrs = tree.nodes[node]
        sizes.append(len(attrs["belief_state"]))
        depths.append(attrs["depth"])
        if "belief_index" in attrs:
            belief_indices.append(attrs["belief_index"])
        else:
            if belief_id is None:
                belief_id = {
                    belief: i for i, belief in enumerate(tree.graph["belief_states"])
                }
            belief_indices.append(belief_id[attrs["belief_state"]])

    measurement_id: dict[tuple, int] | None = None

    # branches[p][measurement_index] = [(child_position, probability, reward)]
    branches: list[dict[int, list[tuple[int, float, float]]]] = [{} for _ in nodes]
    for source, target, data in tree.edges(data=True):
        raw_indices = data.get("measurement_indices")
        if raw_indices is None:
            meas = data["measurement"]
            if measurement_id is None:
                measurement_id = {
                    m: i for i, m in enumerate(tree.graph["measurements"])
                }
            indices = (
                (measurement_id[meas],)
                if not isinstance(meas, list)
                else tuple(measurement_id[m] for m in meas)
            )
        elif isinstance(raw_indices, int):
            indices = (raw_indices,)
        else:
            indices = tuple(raw_indices)
        probability = data.get("probability")
        if probability is None:
            probability = sizes[position[target]] / sizes[position[source]]
        reward = float(data["reward"])
        for index in indices:
            branches[position[source]].setdefault(index, []).append(
                (position[target], probability, reward),
            )

    # Builder assigns node ids breadth-first, so reversed id order is a
    # reverse topological order (every edge goes parent id < child id).
    greedy = (mode or tree.graph.get("payoff_mode", "identification")) == (
        "information_gain"
    )
    node_values: list[tuple[float, float]] = [(0.0, 0.0)] * len(nodes)
    values: dict[tuple[int, int], tuple[float, float]] = {}
    policy: dict[tuple[int, int], tuple[int, ...]] = {}
    for p in range(len(nodes) - 1, -1, -1):
        mover = depths[p] % 2
        if greedy:
            best_value = (0.0, 0.0)
            tied: list[int] = []
            if branches[p]:
                immediate: dict[int, float] = {}
                gain_cache: dict[tuple, float] = {}
                for index, items in branches[p].items():
                    signature = tuple(items)
                    gain = gain_cache.get(signature)
                    if gain is None:
                        gain = sum(prob * rew for _, prob, rew in items)
                        gain_cache[signature] = gain
                    immediate[index] = gain
                best_gain = max(immediate.values())
                tied = sorted(
                    index
                    for index, gain in immediate.items()
                    if gain >= best_gain - 1e-12
                )
                groups: dict[tuple, int] = {}
                for index in tied:
                    signature = tuple(branches[p][index])
                    groups[signature] = groups.get(signature, 0) + 1
                own = other = 0.0
                for signature, count in groups.items():
                    weight = count / len(tied)
                    for child, prob, rew in signature:
                        w = weight * prob
                        cont = node_values[child]
                        own += w * (rew + cont[mover])
                        other += w * cont[1 - mover]
                best_value = (own, other) if mover == 0 else (other, own)
            node_values[p] = best_value
            key = (belief_indices[p], depths[p])
            values[key] = best_value
            policy[key] = tuple(tied)
            continue
        best: float | None = None
        best_value = (0.0, 0.0)
        best_actions: list[int] = []
        # Measurements inducing the same branches share one evaluation.
        evaluated: dict[tuple[tuple[int, float, float], ...], tuple[float, float]] = {}
        for index, items in branches[p].items():
            signature = tuple(items)
            value = evaluated.get(signature)
            if value is None:
                own = other = 0.0
                for child, prob, reward in items:
                    continuation = node_values[child]
                    own += prob * (reward + continuation[mover])
                    other += prob * continuation[1 - mover]
                value = (own, other) if mover == 0 else (other, own)
                evaluated[signature] = value
            if best is None or value[mover] > best + 1e-12:
                best = value[mover]
                best_value = value
                best_actions = [index]
            elif value[mover] >= best - 1e-12:
                best_actions.append(index)
        node_values[p] = best_value
        key = (belief_indices[p], depths[p])
        values[key] = best_value
        policy[key] = tuple(sorted(best_actions))
    return values, policy
