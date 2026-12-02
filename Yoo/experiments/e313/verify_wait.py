"""Check the value of waiting and an admissible tree without an admissible constant response."""
import numpy as np
from joint_wait import SIGNALS, alternatives, optimize, replay, search_follow
from trigger_response import Response, Rule


def probe():
    n = 42
    x = np.ones((n, 7, 2), np.float32)
    x[::2, 2, 0] = 2
    cost = np.zeros((2, n, 22, 4))
    cost[:, :, 4, 0] = 1
    cost[:, :, 7, 0] = 6
    cost[:, 1::2, 7, 1] = 1
    volume = np.full((2, n), 100.)
    original = Response(Rule(4), -1, 0., 0, 0)
    rules = optimize(original, x, cost, volume)
    for name, mode in SIGNALS.items():
        ids = replay([rules[name]] * n, mode, x)[::5]
        target = np.where(np.arange(n) % 2 == 0, 7, 0) if name == "joint_new" else np.full(n, 4)
        np.testing.assert_array_equal(ids, target)
        later = x.copy()
        later[:, 3:] = 123
        np.testing.assert_array_equal(ids, replay([rules[name]] * n, mode, later)[::5])

    x.fill(1)
    x[:14, 1, 0] = 0
    x[-14:, 2, 0] = 2
    first = Response(Rule(4), 1, .5, 0, 1)
    cost.fill(0)
    cost[:, :14, 4, 1] = 1
    cost[:, 14:, 7:9, 0] = 2
    cost[:, 14:28, 7:9, 1] = [-1, 1]
    cost[:, 28:, 7:9, 1] = [1, -1]
    _, gains = search_follow(first, x, cost, volume)
    assert np.isneginf(gains["constant"]) and gains["new_reading"] > 0
    assert all(a.left == a.right for a in alternatives(original))
    assert list(alternatives(Response(Rule(0), -1, 0., 0, 0)))[0].anchor.fixed == 0
    print("verified immediate versus wait value, conditional repair, and stable future replay")


if __name__ == "__main__":
    probe()
