"""Use held-week physical outcomes to route complete base controllers using only opening data."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e315"))
from quality_route import Controller, eligible_days, encode_rule, inputs, quality, replay, replay_rule, train_groups
from inspection import NEUTRAL
from trigger_response import feasible_scores

METHODS = ("held_week", "same_days", "held_constant", "ratio", "pooled")


def starting_features(opening):
    nh, oxygen = opening[..., 2], opening[..., 3]
    return np.stack([nh, oxygen, nh / 4. - oxygen / 2.], axis=-1)


@dataclass(frozen=True)
class Gate:
    policies: tuple
    column: int
    cut: float
    left: int
    right: int

    def select(self, x, mode):
        if mode == "ratio":
            return self.policies[3 if quality(x) else 2]
        use_left = self.column < 0 or starting_features(x)[self.column] <= self.cut
        return self.policies[self.left if use_left else self.right]


def encode(rule):
    params = np.concatenate([encode_rule(p) for p in rule.policies])
    return [*params, rule.column, rule.cut, rule.left, rule.right]


def library_codes(policies, windows):
    x = windows[:, :, :2]
    return np.column_stack([replay_rule([r]*len(x), "load", x)[::5] for r in policies])


def held_codes(weeks, allowed, windows, library):
    """Chronological training rows, with exactly one out-of-week proposal per candidate and date."""
    rows = []
    for w in allowed:
        other = tuple(h for h in allowed if h != w)
        rows.append(library_codes(library(other), windows[weeks == w]))
    return np.concatenate(rows)


def select_gate(policies, codes, features, cost, volume, active=None):
    n = len(features)
    eff = cost[:, np.arange(n)[:, None], codes]
    denom = volume.sum(axis=1)
    scores = feasible_scores(eff.sum(axis=1), denom, n)
    k = int(scores.argmax())
    best = scores[k]
    constant = Gate(policies, -1, 0., k, k)
    rule = constant
    if active is None:
        active = np.ones(n, dtype=bool)
    if active.sum() < 14:
        return rule, constant
    for col in range(features.shape[1]):
        for cut in np.unique(np.quantile(features[active, col], [.25,.5,.75])):
            left = features[:, col] <= cut
            if min((left & active).sum(), (~left & active).sum()) < 7:
                continue
            sums = eff[:, left].sum(axis=1)[:, :, None] + eff[:, ~left].sum(axis=1)[:, None, :]
            scores = feasible_scores(sums, denom, n)
            np.fill_diagonal(scores, -np.inf)
            i,j = np.unravel_index(scores.argmax(), scores.shape)
            if scores[i,j] > best + 1e-12:
                rule, best = Gate(policies, col, float(cut), int(i), int(j)), scores[i,j]
    return rule, constant


def training_sets(history, windows, dates, stage):
    weeks = np.arange(len(windows))//7
    masks, groups = np.unique(eligible_days(dates, history["day"], stage), axis=0, return_inverse=True)

    @lru_cache(maxsize=None)
    def library(allowed):
        valid = np.isin(weeks, allowed)
        rules = train_groups(windows[valid], history["cost"][:,valid], history["volume"][:,valid], include_load=False)
        return NEUTRAL, rules["pooled"].low, rules["quality"].low, rules["quality"].high

    for i, valid in enumerate(masks):
        allowed = tuple(np.unique(weeks[valid]))
        policies = library(allowed)
        yield np.flatnonzero(groups == i), valid, policies, held_codes(weeks, allowed, windows, library)


def fit(history, windows, dates, stage):
    out = {m:[None]*len(dates) for m in METHODS}
    for indexes, valid, policies, codes in training_sets(history, windows, dates, stage):
        x = windows[valid]
        scores = (starting_features(x[:,0]), history["cost"][:,valid], history["volume"][:,valid])
        rule, const = select_gate(policies, codes, *scores)
        same, _ = select_gate(policies, library_codes(policies, x), *scores)
        fitted = {"held_week":rule, "same_days":same, "held_constant":const,
                  "ratio":Gate(policies, 2, 0., 2, 3), "pooled":Gate(policies,-1,0.,1,1)}
        for m, chosen in fitted.items():
            for j in indexes:
                out[m][j] = chosen
    return out
