"""Verify a joint load signal, physical candidate codes and irreversible first crossing in a toy archive."""
import numpy as np
from load_rule import FirstCrossing, Rule, signal, train


def operated(rule, inputs, method):
    policy = FirstCrossing([rule] * len(inputs), method)
    previous = np.zeros(len(inputs), int)
    actions = []
    for slot in range(7):
        obs = np.zeros((len(inputs), 11), np.float32)
        obs[:, [5, 9]] = inputs[:, slot]
        actions.append(policy(np.repeat(obs, 5, axis=0), slot * 12)[::5])
        np.testing.assert_array_equal(policy.codes[previous > 0], previous[previous > 0])
        previous = policy.codes.copy()
    assert (np.stack(actions).astype(bool).sum(axis=0) <= 1).all()
    return np.stack(actions), policy.codes


def probe():
    pairs = np.array([[1, 4], [2, 2], [1, 2], [2, 1]], dtype=float)
    paths = np.tile(pairs[:, None, :], (14, 7, 1))
    n = len(paths)
    costs = np.zeros((2, n, 22, 4))
    volume = np.full((2, n), 100.)
    useful = signal(paths, "load")[:, 0] == 4
    costs[:, useful, 1, 0], costs[:, ~useful, 1, 0] = 2, -3
    for method in ("load", "flow", "ammonium", "fixed"):
        rule = train(paths, costs, volume, method)
        acts, ids = operated(rule, paths, method)
        realized = costs[0, np.arange(n), ids, 0].mean()
        if method == "load":
            assert realized == 1
        else:
            assert realized < 1
        altered = paths.copy()
        altered[:, 1:] += 100
        np.testing.assert_array_equal(operated(rule, altered, method)[0][0], acts[0])
    gate = Rule(-1, 2, True, 3, (3.,) * 7)
    paths[:, 2:, :] = 0
    paths[0, 4] = [4, 4]
    _, hit = operated(gate, paths, "flow")
    assert hit[0] == 15 and (hit[1:] == 0).all()


if __name__ == "__main__":
    probe()
    from run_load import rules_for_dates
    days = np.arange("2021-05-01", "2021-07-24", dtype="datetime64[D]").astype(str)
    rng = np.random.default_rng(302)
    inputs = rng.normal(size=(84, 7, 2))
    costs = rng.normal(size=(2, 84, 22, 4))
    costs[:, :, 0] = 0.
    hist = dict(day=days, cost=costs, volume=np.full((2, 84), 100.))
    before = rules_for_dates(hist, inputs, days[::7], "fit")
    inputs[:7] += 100
    costs[:, :7, 1:] += 10000
    after = rules_for_dates(hist, inputs, days[::7], "fit")
    for method in before:
        assert before[method][0] == after[method][0]
    print("Causal first crossing, product signal, slot and neutral checks passed.")
