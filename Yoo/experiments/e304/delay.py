"""Choose once whether to defer an already triggered, unchanged aeration profile by one slot."""
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e302"))
from load_rule import FirstCrossing, Rule, signal, train
from run_load import eligible_days, encode_rule, verify_stream

METHODS = ("load_change", "immediate", "always_wait", "slot_only")


@dataclass(frozen=True)
class Timing:
    anchor: Rule
    mode: int  # 0 immediate, 1 wait, 2 wait below cut, 3 wait above cut.
    cut: float = 0.


def wait_for(mode, value, cut):
    if mode == 0:
        return np.zeros_like(value, dtype=bool)
    if mode == 1:
        return np.ones_like(value, dtype=bool)
    return value <= cut if mode == 2 else value >= cut


def timing_values(anchors, windows, method):
    slots = (anchors - 1) // 3
    eligible = (slots >= 1) & (slots <= 5)
    if method == "slot_only":
        return eligible, slots
    loads = signal(windows, "load")
    n = np.arange(len(slots))
    safe_slot = np.clip(slots, 1, 6)
    return eligible, loads[n, safe_slot] - loads[n, safe_slot - 1]


def fit(history, windows, dates, stage):
    masks = eligible_days(dates, history["day"], stage)
    unique, inverse = np.unique(masks, axis=0, return_inverse=True)
    result = {m: [None] * len(dates) for m in METHODS}
    for j, keep in enumerate(unique):
        x, cost, vol = windows[keep], history["cost"][:, keep], history["volume"][:, keep]
        anchor = train(x, cost, vol, "load")
        codes = verify_stream([anchor] * len(x), "load", x)[::5]
        for method in METHODS:
            best = Timing(anchor, int(method == "always_wait"))
            if method in ("load_change", "slot_only"):
                active, values = timing_values(codes, x, method)
                cuts = np.unique(np.quantile(values[active], [.25,.5,.75])) if active.any() else []
                candidates = [(0,0.), (1,0.)] + [(mode,float(q)) for q in cuts for mode in (2,3)]
                best_gain = -np.inf
                for mode, cut in candidates:
                    shifted = codes + 3 * (active & wait_for(mode,values,cut))
                    totals = cost[:,np.arange(len(x)),shifted].sum(axis=1)
                    if (totals[:,1:] > len(x)*np.array([0.,0.,.05])).any():
                        continue
                    gain = (100 * totals[:,0] / vol.sum(axis=1)).min()
                    if gain > best_gain:
                        best_gain, best = gain, Timing(anchor,mode,cut)
                assert np.isfinite(best_gain)
            for i in np.flatnonzero(inverse == j):
                result[method][i] = best
    return result


class MatchedSchedule:
    def __init__(self, rules, method):
        self.anchor = FirstCrossing([r.anchor for r in rules], "load")
        self.rules, self.method = rules, method
        self.codes = np.zeros(len(rules), int)
        self.received = self.anchor.received
        self.pending = np.zeros(len(rules), int)
        self.last_load = None

    def __call__(self, obs, step):
        trigger = self.anchor(obs, step)[::5]
        slot = step // 12
        actions = self.pending.copy()
        self.pending.fill(0)
        current = signal(self.received[-1], "load")
        for i in np.flatnonzero(trigger):
            assert not actions[i] and self.codes[i] == 0
            rule = self.rules[i]
            defer = False
            if 1 <= slot <= 5:
                value = slot if self.method == "slot_only" else current[i] - self.last_load[i]
                defer = bool(wait_for(rule.mode, value, rule.cut))
            if defer:
                self.pending[i] = trigger[i]
            else:
                actions[i] = trigger[i]
        moved = actions > 0
        self.codes[moved] = 3 * slot + actions[moved]
        self.last_load = current
        return np.repeat(actions, 5)


def replay(rules, method, windows):
    anchors = verify_stream([r.anchor for r in rules], "load", windows)[::5]
    eligible, v = timing_values(anchors, windows, method)
    delayed = [wait_for(r.mode,value,r.cut) for r,value in zip(rules,v,strict=True)]
    return np.repeat(anchors + 3 * (eligible & delayed), 5)


def encode(rule):
    return [*encode_rule(rule.anchor), rule.mode, rule.cut]
