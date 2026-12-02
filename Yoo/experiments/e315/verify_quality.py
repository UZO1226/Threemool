"""Opening quality, but not inflow, identifies two groups with different useful clocks."""
import numpy as np
from quality_route import Controller, METHODS, fit, replay, train_groups


def probe():
    n = 28
    x = np.ones((n, 7, 4), dtype=np.float32)
    high = np.arange(n)%2 == 0
    x[high, :, 2] = 3.
    cost = np.zeros((2, n, 22, 4))
    cost[:, high, 1, 0] = 2
    cost[:, ~high, 4, 0] = 2
    v = np.full((2, n), 100.)
    rules = train_groups(x, cost, v)
    for mode in METHODS:
        rule = rules[mode]
        expected = replay([rule]*n, mode, x)[::5]
        if mode == "quality":
            np.testing.assert_array_equal(expected, np.where(high, 1, 4))
        if mode == "swapped":
            np.testing.assert_array_equal(expected, np.where(high, 4, 1))
        policy = Controller([rule]*n, mode)
        for j in range(7):
            obs = np.ones((n, 11), dtype=np.float32)
            obs[:, 0] = x[:, j, 2] if j == 0 else 100.
            policy(np.repeat(obs, 5, axis=0), j*12)
        np.testing.assert_array_equal(policy.codes, expected)
    days = np.arange(n)
    obs = np.ones((n, 11))
    obs[:, 0] = x[:, 0, 2]
    history = dict(day=days, obs=obs, cost=cost, volume=v)
    a = fit(history, x, days[::7], "fit")
    cost[:, :7, 1:, 0] += 1200
    b = fit(history, x, days[::7], "fit")
    assert all(a[m][0] == b[m][0] for m in METHODS)
    print("verified start-only routing, differing clocks, swapped assignments and outer week exclusion")


if __name__ == "__main__":
    probe()
