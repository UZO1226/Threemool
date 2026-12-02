"""Learn whether each first-stage leaf should act or wait under the final water constraints."""
from dataclasses import replace
from itertools import product
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e311"))
from reobserve import Controller, eligible_days, encode, inspect, replay, search_follow
from inspection import absolute_codes

SIGNALS = {"joint_new": "new_reading", "fixed_first": "new_reading",
           "joint_old": "first_reading", "joint_constant": "constant"}


def alternatives(first):
    yield first
    anchor = first.anchor.fixed
    if not anchor:
        return
    slot = (anchor - 1) // 3

    def options(original):
        code = int(absolute_codes(anchor, original))
        waiting = original if code > 0 and (code - 1) // 3 > slot else 1
        return [waiting, 2, 3, 4]

    left = options(first.left)
    pairs = zip(left, left) if first.column < 0 else product(left, options(first.right))
    for a, b in pairs:
        rule = replace(first, left=a, right=b)
        if rule != first:
            yield rule


def optimize(first, windows, cost, volume):
    best = dict.fromkeys(SIGNALS, -np.inf)
    out = {}
    for i, candidate in enumerate(alternatives(first)):
        rules, gains = search_follow(candidate, windows, cost, volume)
        for method, mode in SIGNALS.items():
            if method == "fixed_first" and i != 0:
                continue
            if gains[mode] > best[method] + 1e-12:
                best[method], out[method] = gains[mode], rules[mode]
    assert out.keys() == SIGNALS.keys()
    assert best["joint_new"] + 1e-9 >= max(best["fixed_first"], best["joint_constant"])
    return out


def fit(history, windows, dates, stage):
    masks, inverse = np.unique(eligible_days(dates, history["day"], stage), axis=0, return_inverse=True)
    out = {m: [None] * len(dates) for m in SIGNALS}
    for i, keep in enumerate(masks):
        x, cost, volume = windows[keep], history["cost"][:, keep], history["volume"][:, keep]
        first = inspect(x, cost, volume)["joint_inspection"]
        rules = optimize(first, x, cost, volume)
        for method, rule in rules.items():
            for j in np.flatnonzero(inverse == i):
                out[method][j] = rule
    return out
