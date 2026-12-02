"""Fit the same deterministic schedule tree under registered week repetition constraints."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e299"))
from period_tree import best_rule, plans as tree_plans

METHODS = ("any_week", "recent_week", "nominal", "any_week_sensor")


def fit(x, cost, volume, method, weeks):
    groups, counts = np.unique(weeks, return_counts=True)
    assert (counts == 7).all()
    if method not in METHODS:
        raise ValueError(method)
    repeat = groups if method.startswith("any_week") else groups[-1:] if method == "recent_week" else []
    masks = tuple(weeks == g for g in repeat)
    base_method = "period_sensor" if method == "any_week_sensor" else "period_fcsrl"
    return best_rule(x, cost, volume, base_method, repeat_weeks=masks)


def plans(training, features, dates, query, stage):
    return tree_plans(training, features, dates, query, stage, methods=METHODS, tree_fit=fit)
