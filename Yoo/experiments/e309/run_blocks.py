"""Choose a common response with separate physical constraints in two training blocks."""
from functools import partial
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e307"))
from run_response import validate
from week_response import TriggerResponse, encode, replay, training_sets
from trigger_response import LIMIT, Response, absolute_codes, search, trigger_features
from run_load import main

PROJECT = "e309_block_response"
METHODS = ("half_periods", "pooled", "alternating", "half_cancel")


def group_scores(effects, volume, group):
    """Inputs use actual days per group, independently in each simulated plant."""
    total = effects[:, group].sum(axis=1)
    good = (total[..., 1:] <= group.sum() * LIMIT).all(axis=(0, -1))
    pct = 100 * total[..., 0] / volume[:, group].sum(axis=1)[:, None]
    return np.where(good, pct.min(axis=0), -np.inf)


def pick(anchor, codes, x, cost, volume, labels, cancel_only=False):
    opts = np.arange(2 if cancel_only else 8)
    left, right = np.meshgrid(opts, opts, indexing="ij")
    opts_by_side = np.stack([left.ravel(), right.ravel()])
    masks = [labels == label for label in np.unique(labels)]
    active = codes > 0
    splits = [(-1, 0.)]
    if active.sum() >= 14:
        for col in range(x.shape[1]):
            for cut in np.unique(np.quantile(x[active, col], [.25, .5, .75])):
                side = x[:, col] <= cut
                if min(sum(active & side), sum(active & ~side)) >= 7:
                    splits.append((col, cut))
    best, winner = -np.inf, None
    for col, cut in splits:
        if col < 0:
            pairs = np.stack([opts, opts])
            chosen = opts[None, :]
        else:
            pairs = opts_by_side[:, opts_by_side[0] != opts_by_side[1]]
            chosen = np.where(x[:, col, None] <= cut, pairs[0], pairs[1])
        ids = absolute_codes(codes[:, None], chosen)
        effects = cost[:, np.arange(len(x))[:, None], ids]
        scores = np.min([group_scores(effects, volume, g) for g in masks], axis=0)
        index = int(scores.argmax())
        if scores[index] > best + 1e-12:
            best = scores[index]
            winner = Response(anchor, col, float(cut), *map(int, pairs[:, index]))
    assert winner is not None
    return winner


def fit(history, windows, dates, stage):
    rules = {m: [None] * len(dates) for m in METHODS}
    for indexes, keep, weeks, anchor, event in training_sets(history, windows, dates, stage):
        codes = event["crossfit_response"]
        x = trigger_features(codes, windows[keep])
        cost, v = history["cost"][:, keep], history["volume"][:, keep]
        for method in METHODS:
            if method == "pooled":
                rule = search(anchor, codes, x, cost, v, "full_response")
            else:
                group = weeks[keep] % 2 if method == "alternating" else weeks[keep] // 6
                rule = pick(anchor, codes, x, cost, v, group, method == "half_cancel")
            for j in indexes:
                rules[method][j] = rule
    return rules


if __name__ == "__main__":
    audit = partial(validate, project=PROJECT, methods=METHODS, matched="pooled",
                    parent_project="e307_week_response", parent_method="crossfit_response",
                    cancel_only="half_cancel")
    main(project=PROJECT, signals={m: m for m in METHODS}, planner=fit, validate=audit,
         controller=TriggerResponse, encode=encode, replay=replay)
