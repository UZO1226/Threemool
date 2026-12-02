"""Choose a clock and fit its response with independently shared or specialized training days."""
from functools import partial
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e315"))
from quality_route import Controller, Route, encode, fit as fit_routes, inputs, quality, replay, train_groups
from inspection import NEUTRAL, Response, Rule, score, search, trigger_features

METHODS = ("clock_only", "response_only", "both", "neither")


def slot(rule):
    return (rule.anchor.fixed - 1) // 3


def refit_at(clock, source_rule, streams, cost, volume):
    if slot(clock) == slot(source_rule):
        return source_rule
    t = slot(clock)
    if t < 0:
        return NEUTRAL
    first = 3*t + 1
    best, chosen = 0., Response(Rule(first), -1, 0., 1, 1)
    for k in range(first, first+3):
        anchor = Rule(k)
        codes = np.full(len(streams), k)
        x = trigger_features(codes, streams)
        rule = search(anchor, codes, x, cost, volume, "full_response")
        gain = score(rule, codes, x, cost, volume)
        if gain > best + 1e-12:
            chosen, best = rule, gain
    return chosen


def train(x, cost, volume):
    original = train_groups(x, cost, volume, include_load=False)
    group = quality(x[:, 0])
    pooled, both = original["pooled"], original["quality"]
    streams = x[:, :, :2]
    all_days = np.ones(len(x), dtype=bool)
    time_only, response_only = [], []
    for specialist, mask in ((both.low, ~group), (both.high, group)):
        if not mask.any():
            mask = all_days
        time_only.append(refit_at(specialist, pooled.low, streams, cost, volume))
        response_only.append(refit_at(pooled.low, specialist, streams[mask], cost[:, mask], volume[:, mask]))
    return {"clock_only": Route(0., *time_only), "response_only": Route(0., *response_only),
            "both": both, "neither": pooled}


fit = partial(fit_routes, methods=METHODS, trainer=train)
