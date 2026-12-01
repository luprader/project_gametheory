"""Tests for entropy and information_gain in balance_puzzle."""

from math import isclose, log2

from balance_puzzle import BeliefState, entropy, information_gain, possible_measurements


def check(description: str, result: bool) -> None:
    status = "OK" if result else "FAIL"
    print(f"[{status}] {description}")


# --- entropy ---

check("entropy singleton = 0", entropy(frozenset(["A"])) == 0.0)
check("entropy 2 coins = 1.0", entropy(frozenset(["A", "B"])) == 1.0)
check("entropy 3 coins = log2(3)", isclose(entropy(frozenset(["A", "B", "C"])), log2(3)))
check("entropy 4 coins = 2.0", entropy(frozenset(["A", "B", "C", "D"])) == 2.0)
check("entropy is non-negative", entropy(frozenset(["A", "B", "C"])) >= 0)

# --- information_gain ---

coins = ("A", "B", "C", "D")
measurements = possible_measurements(coins)
m_a_vs_b = (("A",), ("B",))   # 1v1
m_ab_vs_cd = (("A", "B"), ("C", "D"))  # 2v2

# useless: neither suspect is on the scale
belief_cd: BeliefState = frozenset(["C", "D"])
check(
    "info_gain(A vs B, {C,D}) = 0  [useless measurement]",
    isclose(information_gain(m_a_vs_b, belief_cd), 0.0),
)

# useless: 2v2 with only C and D suspected (AB vs CD always tips to CD side)
check(
    "info_gain(AB vs CD, {C,D}) = 0  [outcome always the same]",
    isclose(information_gain(m_ab_vs_cd, belief_cd), 0.0),
)

# perfect: resolves {A, B} completely
belief_ab: BeliefState = frozenset(["A", "B"])
check(
    "info_gain(A vs B, {A,B}) = 1.0  [perfect measurement]",
    isclose(information_gain(m_a_vs_b, belief_ab), 1.0),
)

# perfect: resolves {A, B, C} completely (every outcome -> singleton)
belief_abc: BeliefState = frozenset(["A", "B", "C"])
check(
    "info_gain(A vs B, {A,B,C}) = log2(3)  [perfect measurement]",
    isclose(information_gain(m_a_vs_b, belief_abc), log2(3)),
)

# 1v1 better than 2v2 on full belief {A,B,C,D}
belief_all: BeliefState = frozenset(["A", "B", "C", "D"])
ig_1v1 = information_gain(m_a_vs_b, belief_all)
ig_2v2 = information_gain(m_ab_vs_cd, belief_all)
check(
    f"info_gain 1v1 ({ig_1v1:.4f}) > 2v2 ({ig_2v2:.4f}) on full belief",
    ig_1v1 > ig_2v2,
)

# info_gain never exceeds prior entropy
for m in measurements:
    ig = information_gain(m, belief_all)
    if not ig <= entropy(belief_all) + 1e-9:
        check(f"info_gain({m}) <= prior entropy", False)
        break
else:
    check("info_gain <= prior entropy for all measurements", True)
