"""Choose a common aeration schedule by exhaustive constrained depth-one policy search."""
from dataclasses import dataclass
import numpy as np

LIMIT = np.array([0., 0., .05])
METHODS = ("period_fcsrl", "leaf_fcsrl", "period_sensor", "constant")


@dataclass(frozen=True)
class Rule:
    column: int
    threshold: float
    left: int
    right: int
    saving: float

    def prescribe(self, rows):
        if self.column < 0:
            return np.full(len(rows), self.left, dtype=int)
        return np.where(rows[:, self.column] <= self.threshold, self.left, self.right)


def best_rule(x, cost, volume, method, *, repeat_weeks=()):
    """cost[plant,day,schedule] has saved air and three increases in water costs."""
    if method not in METHODS:
        raise ValueError(method)
    n, width = x.shape
    assert cost.shape[:2] == volume.shape == (2, n) and cost.shape[-1] == 4
    assert np.isfinite(x).all() and np.isfinite(cost).all() and np.isfinite(volume).all()
    assert (volume > 0).all() and (cost[:, :, 0] == 0).all()
    total_volume = volume.sum(axis=1)
    amounts = cost.sum(axis=1)
    allowed = (amounts[:, :, 1:] <= n * LIMIT).all(axis=(0, 2))
    for week in repeat_weeks:
        n_week = int(week.sum())
        extra = cost[:, week, :, 1:].sum(axis=1)
        allowed &= (amounts[..., 1:] + extra <= (n + n_week) * LIMIT).all(axis=(0, 2))
    savings = (100 * amounts[:, :, 0] / total_volume[:, None]).min(axis=0)
    action = int(np.where(allowed, savings, -np.inf).argmax())
    best = Rule(-1, 0., action, action, float(savings[action]))
    if method == "constant":
        return best
    if method == "period_sensor":
        width = 11
    for column in range(width):
        for threshold in np.unique(np.quantile(x[:, column], [.25, .5, .75])):
            mask = x[:, column] <= threshold
            count = int(mask.sum())
            if min(count, n - count) < 14:
                continue
            left = cost[:, mask].sum(axis=1)
            right = cost[:, ~mask].sum(axis=1)
            combined = left[:, :, None] + right[:, None, :]
            feasible = (combined[..., 1:] <= n * LIMIT).all(axis=(0, 3))
            for week in repeat_weeks:
                extra_left = cost[:, mask & week, :, 1:].sum(axis=1)
                extra_right = cost[:, ~mask & week, :, 1:].sum(axis=1)
                stressed = combined[..., 1:] + extra_left[:, :, None] + extra_right[:, None, :]
                feasible &= (stressed <= (n + week.sum()) * LIMIT).all(axis=(0, 3))
            if method == "leaf_fcsrl":
                left_ok = (left[..., 1:] <= count * LIMIT).all(axis=(0, 2))
                right_ok = (right[..., 1:] <= (n - count) * LIMIT).all(axis=(0, 2))
                feasible &= left_ok[:, None] & right_ok[None, :]
            # An identical schedule in both leaves was already evaluated in date order.
            np.fill_diagonal(feasible, False)
            gains = (100 * combined[..., 0] / total_volume[:, None, None]).min(axis=0)
            scores = np.where(feasible, gains, -np.inf)
            i, j = np.unravel_index(scores.argmax(), scores.shape)
            if scores[i, j] > best.saving:
                best = Rule(column, float(threshold), int(i), int(j), float(scores[i, j]))
    return best


def plans(training, features, dates, query, stage, *, methods=METHODS, tree_fit=None):
    days = training["day"]
    cuts = np.arange(len(days)) // 7
    assert len(days) == 84 and features.shape == (84, 12) and query.shape == (len(dates), 12)
    assert (np.diff(days.astype("datetime64[D]")) == np.timedelta64(1, "D")).all()
    np.testing.assert_array_equal(training["obs"], features[:, :11])
    if stage == "fit":
        np.testing.assert_array_equal(dates, days[::7])
        np.testing.assert_array_equal(query, features[::7])
        folds = cuts[::7]
    else:
        assert np.all(dates > days[-1])
        folds = np.full(len(dates), -1)
    out = dict(day=dates, training_days=days, opening=query[:, :11], feasibility=query[:, 11], excluded_week=folds)
    for method in methods:
        codes = np.zeros(len(dates), dtype=int)
        rules = np.empty((len(dates), 5))
        for fold in np.unique(folds):
            keep, test = cuts != fold, folds == fold
            args = features[keep], training["cost"][:, keep], training["volume"][:, keep], method
            rule = best_rule(*args) if tree_fit is None else tree_fit(*args, cuts[keep])
            codes[test] = rule.prescribe(query[test])
            rules[test] = [rule.column, rule.threshold, rule.left, rule.right, rule.saving]
        out[method] = codes
        out[method + "_rule"] = rules
    return out
