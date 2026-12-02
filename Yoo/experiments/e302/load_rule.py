"""Fit and operate an observable first-crossing rule for one 3-hour aeration change."""
from dataclasses import dataclass
import numpy as np

METHODS = ("load", "flow", "ammonium", "fixed")
QUANTILES = (.25, .5, .75)


def signal(readings, method):
    q, nh = np.moveaxis(np.asarray(readings, dtype=float), -1, 0)
    if method == "load":
        return q * nh
    if method == "flow":
        return q
    if method == "ammonium":
        return nh
    raise ValueError(method)


@dataclass(frozen=True)
class Rule:
    fixed: int
    start: int = 0
    high: bool = False
    profile: int = 0
    threshold: tuple = (0.,) * 7

    def at(self, slot, measurement):
        if self.fixed >= 0:
            return self.fixed if self.fixed and (self.fixed - 1) // 3 == slot else 0
        if slot < self.start:
            return 0
        crossed = measurement >= self.threshold[slot] if self.high else measurement <= self.threshold[slot]
        return 3 * slot + self.profile if crossed else 0


def train(readings, costs, volume, method):
    n, slots, channels = readings.shape
    options = 1 + 3 * slots
    scenarios = len(costs)
    assert scenarios > 0 and slots > 0 and channels == 2
    assert costs.shape == (scenarios, n, options, 4)
    assert volume.shape == (scenarios, n) and (volume > 0).all()
    assert all(np.isfinite(a).all() for a in (readings, costs, volume))
    np.testing.assert_array_equal(costs[:, :, 0], 0.)
    rules = [Rule(k) for k in range(options)]
    codes = [np.full(n, k, int) for k in range(options)]
    if method != "fixed":
        values = signal(readings, method)
        thresholds = np.quantile(values, QUANTILES, axis=0)
        for start in range(slots):
            for high in (False, True):
                for thr in thresholds:
                    hit = values[:, start:] >= thr[start:] if high else values[:, start:] <= thr[start:]
                    reached = hit.any(axis=1)
                    first = hit.argmax(axis=1) + start
                    for profile in (1, 2, 3):
                        rules.append(Rule(-1, start, high, profile, tuple(thr)))
                        codes.append(np.where(reached, 3 * first + profile, 0))
    chosen = np.stack(codes)
    totals = costs[:, np.arange(n), chosen].sum(axis=2)
    feasible = (totals[..., 1:] <= n * np.array([0., 0., .05])).all(axis=(0, 2))
    gain = (100 * totals[..., 0] / volume.sum(axis=1)[:, None]).min(axis=0)
    score = np.where(feasible, gain, -np.inf)
    return rules[int(score.argmax())]


class FirstCrossing:
    def __init__(self, rules, method):
        self.rules = rules
        self.method = method
        self.codes = np.zeros(len(rules), dtype=int)
        self.received = []

    def __call__(self, obs, step):
        slot = step // 12
        assert step == 12 * len(self.received) and 0 <= slot < 7
        sensors = obs[::5, [5, 9]].copy()
        np.testing.assert_array_equal(obs[:, [5, 9]], np.repeat(sensors, 5, axis=0))
        self.received.append(sensors)
        values = np.zeros(len(sensors)) if self.method == "fixed" else signal(sensors, self.method)
        actions = np.zeros(len(self.rules), dtype=int)
        for i, rule in enumerate(self.rules):
            if self.codes[i] == 0:
                code = rule.at(slot, values[i])
                if code:
                    self.codes[i] = code
                    actions[i] = (code - 1) % 3 + 1
        return np.repeat(actions, 5)
