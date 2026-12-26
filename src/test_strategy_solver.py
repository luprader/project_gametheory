"""Smoke checks for the minimal extensive-form solver."""

from math import isclose, log2

from game_theory import assign_payoffs, build_extensive_form, solve_extensive_form

COINS = ("A", "B", "C", "D")
EXPECTED = {
    (1, "identification"): (0.5, 0.5),
    (1, "information_gain"): (1.5, 0.5),
    (1, "cumulative_ratio"): (0.75, 0.25),
    (2, "identification"): (2 / 3, 1 / 3),
    (2, "information_gain"): (1.5849625007211559, 1.0),
    (2, "cumulative_ratio"): (
        1.5849625007211559 / log2(6),
        1.0 / log2(6),
    ),
}


def main() -> None:
    """Check root values and that policy actions are measurement indices."""
    for count in (1, 2):
        tree = build_extensive_form(count, COINS)
        beliefs = tree.graph["belief_states"]
        measurements = tree.graph["measurements"]
        for mode in ("identification", "information_gain", "cumulative_ratio"):
            assign_payoffs(tree, mode=mode)
            values, policy = solve_extensive_form(tree)
            root = (len(beliefs) - 1, 0)

            expected = EXPECTED[count, mode]
            assert all(
                isclose(a, b, abs_tol=1e-12)
                for a, b in zip(values[root], expected, strict=True)
            )
            assert all(
                isinstance(action, int) and 0 <= action < len(measurements)
                for actions in policy.values()
                for action in actions
            )
            print(
                f"[OK] k={count} {mode}: root={values[root]}, policy[root]={policy[root]}",
            )


if __name__ == "__main__":
    main()
