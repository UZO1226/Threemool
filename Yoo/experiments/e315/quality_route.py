"""Assign a clock and response once using the common opening state of the two plants."""
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e310"))
from inspection import Response, TriggerResponse, eligible_days, encode as encode_rule, inspect, replay as replay_rule
from run_load import slot_inputs

METHODS = ("quality", "load", "swapped", "pooled")


def inputs(record):
    first = np.asarray(record["state"][0], dtype=np.float32)
    memory = np.tile([first[0], max(first[2:5])], (7, 1))
    return np.column_stack([slot_inputs(record), memory])


def quality(x):
    return x[..., 2] / 4 >= x[..., 3] / 2


def loading(x):
    return x[..., 0].astype(float) * x[..., 1].astype(float)


@dataclass(frozen=True)
class Route:
    threshold: float
    low: Response
    high: Response

    def select(self, x, mode):
        if mode == "load":
            high = loading(x) >= self.threshold
        else:
            high = quality(x)
            if mode == "swapped":
                high = not high
        return self.high if high else self.low


def train_groups(x, cost, volume, *, include_load=True):
    streams = x[:, :, :2]
    opening = x[:, 0]
    group = quality(opening)
    load = loading(opening)
    count = int(group.sum())
    cut = float(np.sort(load)[-count]) if count else np.inf
    pooled = inspect(streams, cost, volume)["joint_inspection"]
    result = {"pooled": Route(0., pooled, pooled)}
    partitions = {"quality": group}
    if include_load:
        partitions["load"] = load >= cut
    for mode, high in partitions.items():
        experts = []
        for belongs in (~high, high):
            if belongs.all() or not belongs.any():
                experts.append(pooled)
            else:
                experts.append(inspect(streams[belongs], cost[:, belongs], volume[:, belongs])["joint_inspection"])
        result[mode] = Route(cut if mode == "load" else 0., *experts)
    result["swapped"] = result["quality"]
    return result


def fit(history, windows, dates, stage, *, methods=METHODS, trainer=train_groups):
    state = history["obs"]
    np.testing.assert_array_equal(windows[:, 0, 2], state[:, 0])
    np.testing.assert_array_equal(windows[:, 0, 3], state[:, 2:5].max(axis=1))
    masks, inverse = np.unique(eligible_days(dates, history["day"], stage), axis=0, return_inverse=True)
    out = {m: [None] * len(dates) for m in methods}
    for i, keep in enumerate(masks):
        rules = trainer(windows[keep], history["cost"][:, keep], history["volume"][:, keep])
        for m, rule in rules.items():
            for j in np.flatnonzero(inverse == i):
                out[m][j] = rule
    return out


class Controller:
    def __init__(self, rules, mode):
        self.rules, self.mode = rules, mode
        self.received = []

    def __call__(self, obs, step):
        if step == 0:
            q = obs[::5]
            self.memory = np.column_stack([q[:, 0], q[:, 2:5].max(axis=1)])
            np.testing.assert_array_equal(obs[:, :5], np.repeat(q[:, :5], 5, axis=0))
            opening = np.column_stack([q[:, 5], q[:, 9], self.memory])
            selected = [r.select(x, self.mode) for r, x in zip(self.rules, opening, strict=True)]
            self.policy = TriggerResponse(selected, "load")
        actions = self.policy(obs, step)
        self.received.append(np.column_stack([self.policy.received[-1], self.memory]))
        self.codes = self.policy.codes
        return actions


def replay(rules, mode, windows):
    selected = [r.select(x[0], mode) for r, x in zip(rules, windows, strict=True)]
    return replay_rule(selected, "load", windows[:, :, :2])


def encode(rule):
    return [rule.threshold, *encode_rule(rule.low), *encode_rule(rule.high)]
