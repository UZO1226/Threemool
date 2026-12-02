"""Generate second-stage training requests with or without the request week's outcomes."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e306"))
from trigger_response import (TriggerResponse, eligible_days, encode, replay, search,
                              train, trigger_features, verify_stream)

METHODS = ("crossfit_response", "same_sample", "omit_other_week", "crossfit_cancel")


def requests(weeks, allowed, anchor_for):
    """Each week supplies seven consecutive dates. The size control retains its target."""
    full = anchor_for(allowed)
    by_method = {m: [] for m in METHODS[:3]}
    for i, week in enumerate(allowed):
        other = allowed[(i + 1) % len(allowed)]
        for method, excluded in (("crossfit_response", week), ("omit_other_week", other),
                                 ("same_sample", None)):
            rule = full if excluded is None else anchor_for(tuple(w for w in allowed if w != excluded))
            by_method[method].extend([rule] * np.count_nonzero(weeks == week))
    return full, by_method


def training_sets(history, windows, dates, stage):
    weeks = np.arange(len(windows)) // 7
    masks, group = np.unique(eligible_days(dates, history["day"], stage), axis=0, return_inverse=True)

    @lru_cache(maxsize=None)
    def anchor_for(allowed):
        keep = np.isin(weeks, allowed)
        return train(windows[keep], history["cost"][:, keep], history["volume"][:, keep], "load")

    for i, keep in enumerate(masks):
        allowed = tuple(np.unique(weeks[keep]))
        anchor, training_rules = requests(weeks, allowed, anchor_for)
        x = windows[keep]
        event = {m: verify_stream(rr, "load", x)[::5] for m, rr in training_rules.items()}
        yield np.flatnonzero(group == i), keep, weeks, anchor, event


def fit(history, windows, dates, stage):
    rules = {m: [None] * len(dates) for m in METHODS}
    for indexes, keep, weeks, anchor, event in training_sets(history, windows, dates, stage):
        x = windows[keep]
        event["crossfit_cancel"] = event["crossfit_response"]
        cost, volume = history["cost"][:, keep], history["volume"][:, keep]
        same = event["same_sample"]
        held = np.unique(weeks[~keep])
        fold = str(held[0]) if len(held) else "none"
        for method, codes in event.items():
            if method != "crossfit_cancel":
                print("TRAIN_AUDIT", stage, fold, method, len(codes), (codes > 0).sum(),
                      ((codes > 0) != (same > 0)).sum(), (codes != same).sum(), flush=True)
            response = "cancel_only" if method == "crossfit_cancel" else "full_response"
            rule = search(anchor, codes, trigger_features(codes, x), cost, volume, response)
            for j in indexes:
                rules[method][j] = rule
    return rules
