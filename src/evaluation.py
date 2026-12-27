"""Policy evaluation for solved extensive forms.

Uniform tie-breaking over ``policy[state]`` measurement indices. Call
``assign_payoffs`` and ``solve_extensive_form`` first. Game length is the
depth of the terminal node reached (identified or converged); the player
to move at even depths is player 1.
"""

from typing import Any, cast

import networkx as nx

from game_theory import Core, PayoffMode, _core_rewards


def evaluate_policy(
    game: Core | nx.DiGraph,
    policy: dict[tuple[int, int], tuple[int, ...]],
    *,
    mode: PayoffMode | None = None,
) -> dict:
    """Evaluate ``policy`` exactly under uniform tie-breaking.

    Returns a dict with ``summary`` (expected length, policy-supported
    min/max length, identification probabilities, expected payoffs and
    payoff shares), ``lengths`` (length -> probability), ``by_depth``
    ((depth, pan size) -> joint probability of reaching that depth and
    playing a measurement with that pan size) and ``reach`` (depth ->
    probability of reaching it).
    """
    core: Core | None = None
    if isinstance(game, dict):
        core = game
    elif game.graph.get("core") is not None:
        core = game.graph["core"]
    if core is not None:
        return _evaluate_core(core, policy, mode)
    tree = cast(nx.DiGraph, game)
    nodes = list(tree)
    position = {node: i for i, node in enumerate(nodes)}
    sizes = [len(tree.nodes[n]["belief_state"]) for n in nodes]
    depths = [tree.nodes[n]["depth"] for n in nodes]
    if "belief_index" in tree.nodes[nodes[0]]:
        keys = [(tree.nodes[n]["belief_index"], tree.nodes[n]["depth"]) for n in nodes]
    else:
        belief_id = {b: i for i, b in enumerate(tree.graph["belief_states"])}
        keys = [
            (belief_id[tree.nodes[n]["belief_state"]], tree.nodes[n]["depth"])
            for n in nodes
        ]
    pan_sizes = [len(m[0]) for m in tree.graph["measurements"]]

    # branches[p][measurement] = [(child, probability, reward), ...]
    branches: list[dict[int, list[tuple[int, float, float]]]] = [{} for _ in nodes]
    measurement_id: dict[tuple, int] | None = None
    for source, target, data in tree.edges(data=True):
        raw = data.get("measurement_indices")
        if raw is None:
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
        elif isinstance(raw, int):
            indices = (raw,)
        else:
            indices = tuple(raw)
        probability = data.get("probability")
        if probability is None:
            probability = sizes[position[target]] / sizes[position[source]]
        reward = float(data["reward"])
        for index in indices:
            branches[position[source]].setdefault(index, []).append(
                (position[target], probability, reward),
            )

    def tied(p: int) -> tuple[int, ...]:
        return policy.get(keys[p], ())

    # Backward DP: expected remaining game length, who identifies, payoffs.
    n_nodes = len(nodes)
    exp_len = [0.0] * n_nodes
    p_id = [[0.0, 0.0] for _ in range(n_nodes)]  # by player 0/1
    p_unresolved = [0.0] * n_nodes
    exp_pay = [[0.0, 0.0] for _ in range(n_nodes)]
    for p in range(n_nodes - 1, -1, -1):
        actions = tied(p)
        if not branches[p] or not actions:
            p_unresolved[p] = 0.0 if sizes[p] == 1 else 1.0
            continue
        mover = depths[p] % 2
        groups: dict[tuple, int] = {}
        for index in actions:
            groups[tuple(branches[p][index])] = (
                groups.get(tuple(branches[p][index]), 0) + 1
            )
        for signature, count in groups.items():
            weight = count / len(actions)
            for child, probability, reward in signature:
                w = weight * probability
                exp_len[p] += w * (1 + exp_len[child])
                exp_pay[p][mover] += w * reward
                exp_pay[p][0] += w * exp_pay[child][0]
                exp_pay[p][1] += w * exp_pay[child][1]
                if sizes[child] == 1:
                    p_id[p][mover] += w
                else:
                    p_id[p][0] += w * p_id[child][0]
                    p_id[p][1] += w * p_id[child][1]
                    p_unresolved[p] += w * p_unresolved[child]

    # Forward pass: reach probabilities, length distribution, pan sizes.
    reach = [0.0] * n_nodes
    reach[position[tree.graph["root"]]] = 1.0
    lengths: dict[int, float] = {}
    by_depth: dict[tuple[int, int], float] = {}
    reach_by_depth: dict[int, float] = {}
    for p in range(n_nodes):
        if reach[p] == 0.0:
            continue
        actions = tied(p)
        if not branches[p] or not actions:
            lengths[depths[p]] = lengths.get(depths[p], 0.0) + reach[p]
            continue
        depth = depths[p]
        reach_by_depth[depth] = reach_by_depth.get(depth, 0.0) + reach[p]
        pan_counts: dict[int, int] = {}
        for index in actions:
            pan_counts[pan_sizes[index]] = pan_counts.get(pan_sizes[index], 0) + 1
        for pan, count in pan_counts.items():
            key = (depth, pan)
            by_depth[key] = by_depth.get(key, 0.0) + reach[p] * count / len(actions)
        groups: dict[tuple, int] = {}
        for index in actions:
            groups[tuple(branches[p][index])] = (
                groups.get(tuple(branches[p][index]), 0) + 1
            )
        for signature, count in groups.items():
            weight = reach[p] * count / len(actions)
            for child, probability, _reward in signature:
                reach[child] += weight * probability

    root = position[tree.graph["root"]]
    support = [d for d, prob in lengths.items() if prob > 1e-15]
    pay0, pay1 = exp_pay[root]
    total_pay = pay0 + pay1
    return {
        "summary": {
            "expected_length": exp_len[root],
            "min_length": min(support) if support else 0,
            "max_length": max(support) if support else 0,
            "structural_max_depth": max(depths) if depths else 0,
            "p_player1_identifies": p_id[root][0],
            "p_player2_identifies": p_id[root][1],
            "p_unresolved": p_unresolved[root],
            "expected_payoff_player1": pay0,
            "expected_payoff_player2": pay1,
            "payoff_share_player1": pay0 / total_pay if total_pay > 0 else 0.0,
            "payoff_share_player2": pay1 / total_pay if total_pay > 0 else 0.0,
        },
        "lengths": lengths,
        "by_depth": by_depth,
        "reach": reach_by_depth,
    }


def _evaluate_core(
    core: Core,
    policy: dict[tuple[int, int], tuple[int, ...]],
    mode: PayoffMode | None = None,
) -> dict[str, Any]:
    """Evaluate ``policy`` directly on the compact core (uniform ties)."""
    resolved: PayoffMode = mode or core.get("payoff_mode", "identification")
    rewards = _core_rewards(core, resolved)
    node_belief, node_depth = core["node_belief"], core["node_depth"]
    indptr = core["indptr"]
    e_child, e_meas, e_prob = core["edge_child"], core["edge_meas"], core["edge_prob"]
    sizes = core["belief_sizes"]
    node_sizes = [sizes[int(b)] for b in node_belief]
    pan_sizes = [len(m[0]) for m in core["measurements"]]
    n = len(node_belief)

    def tied(p: int) -> tuple[int, ...]:
        return policy.get((int(node_belief[p]), int(node_depth[p])), ())

    def groups_for(
        p: int,
        actions: tuple[int, ...],
    ) -> dict[tuple[tuple[int, float, float], ...], int]:
        items_by_meas: dict[int, list[tuple[int, float, float]]] = {}
        wanted = set(actions)
        for e in range(indptr[p], indptr[p + 1]):
            idx = int(e_meas[e])
            if idx in wanted:
                items_by_meas.setdefault(idx, []).append(
                    (int(e_child[e]), float(e_prob[e]), float(rewards[e])),
                )
        groups: dict[tuple[tuple[int, float, float], ...], int] = {}
        for idx in actions:
            signature = tuple(items_by_meas.get(idx, ()))
            groups[signature] = groups.get(signature, 0) + 1
        return groups

    exp_len = [0.0] * n
    p_id = [[0.0, 0.0] for _ in range(n)]
    p_unr = [0.0] * n
    exp_pay = [[0.0, 0.0] for _ in range(n)]
    for p in range(n - 1, -1, -1):
        actions = tied(p)
        if indptr[p] == indptr[p + 1] or not actions:
            p_unr[p] = 0.0 if node_sizes[p] == 1 else 1.0
            continue
        mover = int(node_depth[p]) % 2
        for signature, count in groups_for(p, actions).items():
            weight = count / len(actions)
            for child, prob, rew in signature:
                w = weight * prob
                exp_len[p] += w * (1 + exp_len[child])
                exp_pay[p][mover] += w * rew
                exp_pay[p][0] += w * exp_pay[child][0]
                exp_pay[p][1] += w * exp_pay[child][1]
                if node_sizes[child] == 1:
                    p_id[p][mover] += w
                else:
                    p_id[p][0] += w * p_id[child][0]
                    p_id[p][1] += w * p_id[child][1]
                    p_unr[p] += w * p_unr[child]

    reach = [0.0] * n
    reach[core["root"]] = 1.0
    lengths: dict[int, float] = {}
    by_depth: dict[tuple[int, int], float] = {}
    reach_bd: dict[int, float] = {}
    for p in range(n):
        if reach[p] == 0.0:
            continue
        actions = tied(p)
        depth = int(node_depth[p])
        if indptr[p] == indptr[p + 1] or not actions:
            lengths[depth] = lengths.get(depth, 0.0) + reach[p]
            continue
        reach_bd[depth] = reach_bd.get(depth, 0.0) + reach[p]
        pan_counts: dict[int, int] = {}
        for idx in actions:
            pan_counts[pan_sizes[idx]] = pan_counts.get(pan_sizes[idx], 0) + 1
        for pan, cnt in pan_counts.items():
            key = (depth, pan)
            by_depth[key] = by_depth.get(key, 0.0) + reach[p] * cnt / len(actions)
        for signature, cnt in groups_for(p, actions).items():
            weight = reach[p] * cnt / len(actions)
            for child, prob, _rew in signature:
                reach[child] += weight * prob

    root = core["root"]
    support = [d for d, prob in lengths.items() if prob > 1e-15]
    pay0, pay1 = exp_pay[root]
    total_pay = pay0 + pay1
    depths = [int(d) for d in node_depth]
    return {
        "summary": {
            "expected_length": exp_len[root],
            "min_length": min(support) if support else 0,
            "max_length": max(support) if support else 0,
            "structural_max_depth": max(depths) if depths else 0,
            "p_player1_identifies": p_id[root][0],
            "p_player2_identifies": p_id[root][1],
            "p_unresolved": p_unr[root],
            "expected_payoff_player1": pay0,
            "expected_payoff_player2": pay1,
            "payoff_share_player1": pay0 / total_pay if total_pay > 0 else 0.0,
            "payoff_share_player2": pay1 / total_pay if total_pay > 0 else 0.0,
        },
        "lengths": lengths,
        "by_depth": by_depth,
        "reach": reach_bd,
    }
