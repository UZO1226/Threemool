"""The best unconditional clock is different from the best clock for adaptive decisions."""
import numpy as np
from inspection import METHODS, fit, inspect, replay


def probe():
    n = 28
    window = np.ones((n, 7, 2), np.float32)
    group = np.arange(n) % 2 == 0
    window[group, 2, 0] = 2
    cost = np.zeros((2, n, 22, 4))
    cost[:, :, 1, 0] = 1
    cost[:, :, 7, 0] = 6
    cost[:, ~group, 7, 1] = 1
    volume = np.full((2, n), 100.)
    rules = inspect(window, cost, volume)
    assert rules["sequential"].anchor.fixed == rules["fixed"].anchor.fixed == 1
    for method in ("joint_inspection", "joint_cancel"):
        rule = rules[method]
        assert (rule.anchor.fixed - 1) // 3 == 2
        expected = 5 * [7] + 5 * [0]
        np.testing.assert_array_equal(replay([rule] * n, method, window), np.tile(expected, n // 2))
        later = window.copy()
        later[:, 3:] *= 100
        np.testing.assert_array_equal(replay([rule] * n, method, later), replay([rule] * n, method, window))
    days = np.arange(n)
    history = dict(day=days, cost=cost, volume=volume)
    first = fit(history, window, days[::7], "fit")
    cost[:, :7, 1:, 0] = 12345
    window[:7] *= 7
    second = fit(history, window, days[::7], "fit")
    for method in METHODS:
        assert first[method][0] == second[method][0]
    print("verified conditional inspection value, held-week exclusion and future invariance")


if __name__ == "__main__":
    probe()
