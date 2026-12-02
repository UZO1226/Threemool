"""Choose post-hour-three schedules using only a completed influent observation window."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e291"))
from prescribe import STARTS, objective

CHANNELS = [5, 6, 9]
ALLOWED = np.r_[0, 4:22]
METHODS = ("ordered_prefix", "last_reading", "mean_reading", "opening_only")


def eligible_days(dates, training_days, stage):
    if stage == "fit":
        np.testing.assert_array_equal(dates, training_days[::7])
        return np.arange(len(training_days))[None, :] // 7 != np.arange(len(dates))[:, None]
    assert np.all(dates > training_days[-1])
    return np.ones((len(dates), len(training_days)), dtype=bool)


def standardized_mean(diff, scale):
    keep = scale > 0
    if not keep.any():
        return np.zeros(len(diff))
    return (diff[:, keep] / scale[keep]).mean(axis=1)


def scaled_features(values):
    scale = values.std(axis=0)
    scale[np.ptp(values, axis=0) == 0] = 0
    return scale


def schedule(history, eligible, opening, observed, method):
    if method not in METHODS:
        raise ValueError(method)
    ix = np.flatnonzero(eligible)
    x = history["obs"][ix].astype(float)
    raw = history["prefix"][ix].astype(float)
    assert raw.shape == (len(ix), 13, 3) and observed.shape == (13, 3)
    assert np.isfinite(raw).all() and np.isfinite(observed).all()
    assert np.isfinite(x).all() and np.isfinite(opening).all() and len(ix) >= 4
    distance = standardized_mean(abs(x - opening), scaled_features(x))
    if method != "opening_only":
        difference = raw - observed
        if method == "ordered_prefix":
            effect = np.sqrt(np.mean(difference**2, axis=1))
        elif method == "mean_reading":
            effect = abs(difference.mean(axis=1))
        else:
            effect = abs(difference[:, -1])
        distance += standardized_mean(effect, scaled_features(raw.reshape(-1, 3)))
    neighbors = ix[np.argsort(distance, kind="stable")[:4]]
    cost = history["cost"][:, neighbors].mean(axis=1)[:, None, ALLOWED, :]
    volume = history["volume"][:, neighbors].mean(axis=1)[:, None]
    code = int(ALLOWED[objective(cost, volume).item()])
    return code, neighbors


class ObservedSchedule:
    def __init__(self, history, eligible, method):
        self.history = history
        self.eligible = eligible
        self.method = method
        self.readings = []
        self.codes = None

    def observe(self, obs, step):
        if step != len(self.readings) or not 0 <= step <= 12:
            raise ValueError("unexpected prefix observation time")
        if step == 0:
            self.initial = obs[::5].copy()
            np.testing.assert_array_equal(obs, np.repeat(self.initial, 5, axis=0))
        received = obs[::5, CHANNELS].copy()
        np.testing.assert_array_equal(obs[:, CHANNELS], np.repeat(received, 5, axis=0))
        self.readings.append(received)

    def __call__(self, obs, step):
        if step == 0:
            return np.zeros(len(obs), dtype=int)
        if step == 12:
            if len(self.readings) != 13:
                raise ValueError("three hours of aligned influent observations required")
            self.prefix = np.stack(self.readings, axis=1)
            choices = [schedule(self.history, mask, x, prefix, self.method)
                       for mask, x, prefix in zip(self.eligible, self.initial, self.prefix, strict=True)]
            self.neighbors = np.stack([near for _, near in choices])
            self.codes = np.repeat([code for code, _ in choices], 5)
        slot = STARTS.index(step)
        return np.where((self.codes > 0) & ((self.codes - 1) // 3 == slot), (self.codes - 1) % 3 + 1, 0)
