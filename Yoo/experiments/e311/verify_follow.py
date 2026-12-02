"""Check fresh information, irreversibility of an already executed action, and end slots."""
import numpy as np
from reobserve import METHODS, Controller, Follow, fit_follow, replay
from trigger_response import Response, Rule


def operate(rules, method, windows):
    policy = Controller(rules, method)
    counts = np.zeros(len(rules), int)
    for slot in range(7):
        obs = np.zeros((len(rules), 11))
        obs[:, [5, 9]] = windows[:, slot]
        counts += policy(np.repeat(obs, 5, axis=0), slot * 12)[::5] != 0
    assert (counts <= 1).all() and not policy.pending.any()
    np.testing.assert_array_equal(counts, policy.codes != 0)
    np.testing.assert_array_equal(np.repeat(policy.codes, 5), replay(rules, method, windows))
    return policy.codes


def probe():
    n = 28
    x = np.ones((n, 7, 2), dtype=np.float32)
    high = np.arange(n) % 2 == 0
    x[high, 2, 0] = 2
    cost = np.zeros((2, n, 22, 4))
    cost[:, :, 7, 0] = 4
    cost[:, ~high, 7, 1] = 1
    first = Response(Rule(4), -1, 0., 1, 1)
    rules = fit_follow(first, x, cost, np.full((2, n), 100.))
    for m in METHODS:
        ids = operate([rules[m]] * n, m, x)
        np.testing.assert_array_equal(ids, np.where(high, 7, 0) if m == "new_reading" else np.zeros(n))
        later = x.copy()
        later[:, 3:] *= 100
        np.testing.assert_array_equal(operate([rules[m]] * n, m, later), ids)
    cases = [(4, 0, 1, 4), (4, 6, 0, 8), (1, 1, 2, 4),
             (19, 1, 2, 0), (19, 0, 2, 19), (0, 1, 2, 0)]
    frozen = [Follow(Response(Rule(code), -1, 0., opt, opt), -1, 0., second, second)
              for code, opt, second, _ in cases]
    np.testing.assert_array_equal(operate(frozen, "constant", x[:len(frozen)]), [v[3] for v in cases])
    print("verified new measurement value, original commitment and one execution at most")


if __name__ == "__main__":
    probe()
