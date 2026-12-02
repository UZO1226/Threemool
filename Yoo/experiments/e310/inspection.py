"""Optimize a daily inspection time using the value achievable after reading its sensors."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e306"))
from trigger_response import (LIMIT, Response, Rule, TriggerResponse, absolute_codes,
                              eligible_days, encode, replay, search, train, trigger_features)

METHODS = ("joint_inspection", "sequential", "joint_cancel", "fixed")
NEUTRAL = Response(Rule(0), -1, 0., 0, 0)


def score(rule, codes, x, cost, volume):
    options = rule.left if rule.column < 0 else np.where(x[:, rule.column] <= rule.cut, rule.left, rule.right)
    ids = absolute_codes(codes, options)
    total = cost[:, np.arange(len(ids)), ids].sum(axis=1)
    assert (total[:, 1:] <= len(ids) * LIMIT + 1e-11).all()
    return (100 * total[:, 0] / volume.sum(axis=1)).min()


def inspect(windows, cost, volume):
    unconditional = train(windows, cost, volume, "fixed")
    rules = dict.fromkeys(METHODS, NEUTRAL)
    rules["fixed"] = Response(unconditional, -1, 0., 0, 0)
    best = {"joint_inspection": 0., "joint_cancel": 0.}
    sequential_gain = fixed_gain = 0.
    for code in range(1, 22):
        anchor = Rule(code)
        codes = np.full(len(windows), code)
        x = trigger_features(codes, windows)
        for method, family in (("joint_inspection", "full_response"), ("joint_cancel", "cancel_only")):
            rule = search(anchor, codes, x, cost, volume, family)
            gain = score(rule, codes, x, cost, volume)
            if gain > best[method] + 1e-12:
                best[method], rules[method] = gain, rule
            if method == "joint_inspection" and code == unconditional.fixed:
                rules["sequential"] = rule
                sequential_gain = gain
                fixed_gain = score(rules["fixed"], codes, x, cost, volume)
    assert best["joint_inspection"] + 1e-9 >= max(best["joint_cancel"], sequential_gain, fixed_gain)
    return rules


def fit(history, windows, dates, stage):
    masks, inverse = np.unique(eligible_days(dates, history["day"], stage), axis=0, return_inverse=True)
    out = {m: [None] * len(dates) for m in METHODS}
    for i, keep in enumerate(masks):
        rules = inspect(windows[keep], history["cost"][:, keep], history["volume"][:, keep])
        for method, rule in rules.items():
            for day in np.flatnonzero(inverse == i):
                out[method][day] = rule
    return out
