"""Discriminate leaf compensation from plant compensation and check held-week isolation."""
import numpy as np
from period_tree import METHODS, best_rule, plans


def probe():
    x = np.zeros((84, 12))
    x[42:, 11] = 1
    volume = np.full((2, 84), 100.)
    cost = np.zeros((2, 84, 3, 4))
    cost[:, :42, 1, :2] = [9, 1]
    cost[:, 42:, 1, :2] = [-10, 1]
    cost[:, 42:, 2, :2] = [3, -1]
    cost[:, :42, 2, :2] = [-10, 0]
    best = best_rule(x, cost, volume, "period_fcsrl")
    assert (best.column, best.left, best.right, best.saving) == (11, 1, 2, 6.)
    assert best_rule(x, cost, volume, "leaf_fcsrl").saving == 1.5
    assert best_rule(x, cost, volume, "period_sensor").saving == 0
    np.testing.assert_array_equal(best.prescribe(x), [best.prescribe(row[None])[0] for row in x])
    coupled = cost.copy()
    coupled[0, :, 1:, 1], coupled[1, :, 1:, 1] = -1, 1
    for method in METHODS:
        assert best_rule(x, coupled, volume, method).saving == 0
        assert best_rule(x, cost * 0, volume, method).column == -1
    days = np.arange('2021-05-01','2021-07-24', dtype='datetime64[D]').astype(str)
    training = dict(day=days, obs=x[:, :11], cost=cost, volume=volume)
    a = plans(training, x, days[::7], x[::7], "fit")
    cost[:, :7, 1:] = 1e4
    b = plans(training, x, days[::7], x[::7], "fit")
    for method in METHODS:
        assert a[method][0] == b[method][0]
        np.testing.assert_array_equal(a[method + "_rule"][0], b[method + "_rule"][0])


if __name__ == "__main__":
    probe()
    print("Synthetic leaf and plant constraints, tie, inference and held-week checks passed.")
