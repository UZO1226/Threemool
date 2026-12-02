"""Independently enumerate rules and physically duplicate seven days before evaluating costs."""
import numpy as np
from week_tree import METHODS, fit, plans


def enumerate_copies(x, cost, volume, method):
    n, width = x.shape
    groups = np.arange(n) // 7
    repeats = [np.arange(n)]
    if method != "nominal":
        included = np.unique(groups) if method.startswith("any_week") else [groups[-1]]
        repeats.extend(np.r_[np.arange(n), np.flatnonzero(groups == g)] for g in included)
    options = range(cost.shape[2])
    neutral = (-1, 0., 0, 0)
    best, score = neutral, 0.
    patterns = [(-1, 0., np.ones(n, bool))]
    for column in range(11 if method == "any_week_sensor" else width):
        for cut in np.unique(np.quantile(x[:, column], [.25, .5, .75])):
            mask = x[:, column] <= cut
            if min(mask.sum(), (~mask).sum()) >= 14:
                patterns.append((column, float(cut), mask))
    for column, cut, mask in patterns:
        for i in options:
            for j in ([i] if column == -1 else options):
                if column >= 0 and i == j:
                    continue
                assigned = np.where(mask, i, j)
                effects = cost[:, np.arange(n), assigned]
                if any((effects[:, ix, 1:].mean(axis=1) > [0., 0., .05]).any() for ix in repeats):
                    continue
                gain = (100 * effects[..., 0].sum(axis=1) / volume.sum(axis=1)).min()
                if gain > score:
                    score, best = gain, (column, cut, i, j)
    return best, score


def probe():
    x = np.zeros((84, 12))
    x[42:, 11] = 1
    v = np.full((2, 84), 100.)
    weeks = np.arange(84) // 7
    c = np.zeros((2, 84, 4, 4))
    c[:, :, 1, :2] = [6, -1]
    c[:, :7, 1, 1] = 8  # Neutral overall, but not robust to an extra adverse week.
    c[:, :, 2, 0] = 2
    c[:, :42, 3, 0], c[:, 42:, 3, 0] = 5, -2
    c[0, :, 3, 2], c[1, :, 3, 2] = 1, -8
    for method in METHODS:
        rule = fit(x, c, v, method, weeks)
        exact, score = enumerate_copies(x, c, v, method)
        assert (rule.column, rule.threshold, rule.left, rule.right) == exact
        np.testing.assert_allclose(rule.saving, score, atol=1e-12, rtol=0)
    assert fit(x, c, v, "nominal", weeks).saving == 6
    assert fit(x, c, v, "any_week", weeks).saving < 6
    assert fit(x, c, v, "recent_week", weeks).saving == 6
    days = np.arange("2021-05-01","2021-07-24",dtype="datetime64[D]").astype(str)
    training = dict(day=days, obs=x[:, :11], cost=c, volume=v)
    before = plans(training, x, days[::7], x[::7], "fit")
    c[:, :7, 1:] = 1e5
    after = plans(training, x, days[::7], x[::7], "fit")
    for method in METHODS:
        np.testing.assert_array_equal(before[method + "_rule"][0], after[method + "_rule"][0])


if __name__ == "__main__":
    probe()
    print("Explicit seven-day duplications, matched empirical rule and held-week checks passed.")
