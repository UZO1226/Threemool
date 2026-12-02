"""Reassess an unexecuted daily intervention once, when the next inflow reading arrives."""
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e310"))
from inspection import absolute_codes, eligible_days, encode as encode_first, inspect
from trigger_response import feasible_scores, features, trigger_features

METHODS = ("new_reading", "first_reading", "constant", "retain")


@dataclass(frozen=True)
class Follow:
    first: object
    column: int = -1
    cut: float = 0.
    left: int = 0
    right: int = 0

    def choose(self, x):
        return self.left if self.column < 0 else np.where(x[..., self.column] <= self.cut, self.left, self.right)


def second_code(original, slot, option):
    return np.where(option == 0, original, np.where(option == 1, 0, 3 * slot + option - 1))


def opportunities(first, windows):
    n = len(windows)
    anchor = first.anchor.fixed
    slot = max((anchor - 1) // 3, 0)
    initial_x = trigger_features(np.full(n, anchor), windows)
    choices = [first.choose(row) for row in initial_x]
    original = absolute_codes(anchor, choices)
    active = (anchor > 0) & (slot < 6) & ((original == 0) | ((original - 1) // 3 > slot))
    next_slot = min(slot + 1, 6)
    updated_x = features(next_slot, windows[:, next_slot], windows[:, slot])
    return original, active, next_slot, initial_x, updated_x


def candidates(x, active, conditional):
    yield -1, 0.
    if conditional and active.sum() >= 14:
        for column in range(x.shape[1]):
            for cut in np.unique(np.quantile(x[active, column], [.25, .5, .75])):
                left = x[:, column] <= cut
                if min((left & active).sum(), (~left & active).sum()) >= 7:
                    yield column, cut


def search_follow(first, windows, cost, volume):
    original, active, slot, old, new = opportunities(first, windows)
    ids = np.where(active[:, None], second_code(original[:, None], slot, np.arange(5)), original[:, None])
    effects = cost[:, np.arange(len(windows))[:, None], ids]
    size = len(windows)
    totals = volume.sum(axis=1)
    scores = feasible_scores(effects.sum(axis=1), totals, size)
    k = int(scores.argmax())
    constant = Follow(first, -1, 0., k, k) if np.isfinite(scores[k]) else None
    gains = {"retain": scores[0], "constant": scores[k]}
    rules = {"retain": Follow(first), "constant": constant}
    for method, x in (("first_reading", old), ("new_reading", new)):
        rule, best = constant, scores[k]
        for col, cut in candidates(x, active, True):
            if col < 0:
                continue
            left = x[:, col] <= cut
            sums = effects[:, left].sum(axis=1)[:, :, None] + effects[:, ~left].sum(axis=1)[:, None, :]
            score = feasible_scores(sums, totals, size)
            i, j = np.unravel_index(score.argmax(), score.shape)
            if score[i, j] > best + 1e-12:
                rule, best = Follow(first, col, float(cut), int(i), int(j)), score[i, j]
        rules[method], gains[method] = rule, best
    return rules, gains


def fit_follow(first, windows, cost, volume):
    rules, gains = search_follow(first, windows, cost, volume)
    assert np.isfinite(gains["retain"])
    return rules


def fit(history, windows, dates, stage):
    masks, inverse = np.unique(eligible_days(dates, history["day"], stage), axis=0, return_inverse=True)
    out = {m: [None] * len(dates) for m in METHODS}
    for i, keep in enumerate(masks):
        x, cost, volume = windows[keep], history["cost"][:, keep], history["volume"][:, keep]
        first = inspect(x, cost, volume)["joint_inspection"]
        rules = fit_follow(first, x, cost, volume)
        for method, rule in rules.items():
            for j in np.flatnonzero(inverse == i):
                out[method][j] = rule
    return out


def replay(rules, method, windows):
    out = []
    for rule, window in zip(rules, windows, strict=True):
        original, active, slot, old, new = opportunities(rule.first, window[None])
        option = rule.choose(old if method == "first_reading" else new)
        out.extend(np.where(active, second_code(original, slot, option), original))
    return np.repeat(out, 5)


def encode(rule):
    return [*encode_first(rule.first), rule.column, rule.cut, rule.left, rule.right]


class Controller:
    def __init__(self, rules, method):
        self.rules, self.method = rules, method
        self.received = []
        self.codes = np.zeros(len(rules), dtype=int)
        self.original = np.zeros(len(rules), dtype=int)
        self.pending = np.zeros(len(rules), dtype=bool)
        self.first_x = np.zeros((len(rules), 5))

    def __call__(self, obs, step):
        slot = step // 12
        assert step == 12 * len(self.received) and slot < 7
        measured = obs[::5, [5, 9]].copy()
        np.testing.assert_array_equal(obs[:, [5, 9]], np.repeat(measured, 5, axis=0))
        previous = self.received[-1] if slot else measured
        self.received.append(measured)
        x = features(slot, measured, previous)
        actions = np.zeros(len(self.rules), dtype=int)
        for i, rule in enumerate(self.rules):
            if self.pending[i]:
                values = self.first_x[i] if self.method == "first_reading" else x[i]
                selected = int(second_code(self.original[i], slot, rule.choose(values)))
                self.pending[i] = False
            else:
                anchor = rule.first.anchor.fixed
                if anchor <= 0 or (anchor - 1) // 3 != slot:
                    continue
                selected = int(absolute_codes(anchor, rule.first.choose(x[i])))
                self.original[i] = selected
                if slot < 6 and (selected == 0 or (selected - 1) // 3 > slot):
                    self.first_x[i] = x[i]
                    self.pending[i] = True
                    continue
            if selected:
                assert self.codes[i] == 0 and (selected - 1) // 3 == slot
                self.codes[i] = selected
                actions[i] = (selected - 1) % 3 + 1
        return np.repeat(actions, 5)
