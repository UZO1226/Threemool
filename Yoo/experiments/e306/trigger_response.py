"""Fit a constrained trigger-time response and operate it without future measurements."""
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e302"))
from load_rule import FirstCrossing, Rule, train
from run_load import eligible_days, encode_rule, verify_stream

METHODS = ("full_response", "mandatory", "cancel_only", "constant_response")
OPTIONS = {m: np.arange(8) for m in METHODS}
OPTIONS["mandatory"] = np.r_[0, 2:8]
OPTIONS["cancel_only"] = np.arange(2)
LIMIT = np.array([0., 0., .05])


@dataclass(frozen=True)
class Response:
    anchor: Rule
    column: int
    cut: float
    left: int
    right: int

    def choose(self, values):
        return self.left if self.column < 0 or values[self.column] <= self.cut else self.right


def absolute_codes(anchor, option):
    """Keep, cancel, three profiles now, or three profiles one permitted slot later."""
    active = np.asarray(anchor)
    slot = np.maximum((active - 1) // 3, 0)
    opt = np.asarray(option)
    deferred = (opt >= 5) & (slot >= 1) & (slot <= 5)
    changed = 3 * (slot + deferred) + (opt - 2) % 3 + 1
    return np.where((active == 0) | (opt == 1), 0, np.where(opt == 0, active, changed))


def features(slot, current, previous):
    q, nh = np.moveaxis(current.astype(float), -1, 0)
    prior = np.prod(previous.astype(float), axis=-1)
    return np.stack([np.broadcast_to(slot, q.shape), q, nh, q * nh, q * nh - prior], axis=-1)


def trigger_features(codes, windows):
    row = np.arange(len(codes))
    slot = np.maximum((codes - 1) // 3, 0)
    return features(slot, windows[row,slot], windows[row,np.maximum(slot-1,0)])


def feasible_scores(sums, volume, n):
    feasible = (sums[...,1:] <= n * LIMIT).all(axis=(0,-1))
    ratio = sums[...,0] / volume.reshape((2,) + (1,) * (sums.ndim-2))
    return np.where(feasible, 100 * ratio.min(axis=0), -np.inf)


def search(anchor, codes, x, cost, volume, method):
    opts = OPTIONS[method]
    n = len(codes)
    selected = absolute_codes(codes[:,None], opts[None,:])
    effects = cost[:,np.arange(n)[:,None],selected]
    score = feasible_scores(effects.sum(axis=1), volume.sum(axis=1), n)
    k = int(score.argmax())
    best_score = score[k]
    assert np.isfinite(best_score)
    best = Response(anchor,-1,0.,int(opts[k]),int(opts[k]))
    active = codes != 0
    if method == "constant_response" or active.sum() < 14:
        return best
    for column in range(x.shape[1]):
        for cut in np.unique(np.quantile(x[active,column],[.25,.5,.75])):
            left = x[:,column] <= cut
            if min((left & active).sum(), (~left & active).sum()) < 7:
                continue
            sums = effects[:,left].sum(axis=1)[:,:,None] + effects[:,~left].sum(axis=1)[:,None]
            scores = feasible_scores(sums,volume.sum(axis=1),n)
            np.fill_diagonal(scores,-np.inf)
            i,j = np.unravel_index(scores.argmax(), scores.shape)
            if scores[i,j] > best_score + 1e-12:
                best_score = scores[i,j]
                best = Response(anchor,column,float(cut),int(opts[i]),int(opts[j]))
    return best


def fit(history, windows, dates, stage):
    unique, inverse = np.unique(eligible_days(dates, history["day"], stage), axis=0, return_inverse=True)
    out = {m: [None] * len(dates) for m in METHODS}
    for group, keep in enumerate(unique):
        x, cost, volume = windows[keep], history["cost"][:,keep], history["volume"][:,keep]
        anchor = train(x,cost,volume,"load")
        codes = verify_stream([anchor]*len(x),"load",x)[::5]
        f = trigger_features(codes,x)
        for method in METHODS:
            rule = search(anchor,codes,f,cost,volume,method)
            for i in np.flatnonzero(inverse==group):
                out[method][i] = rule
    return out


class TriggerResponse:
    def __init__(self, rules, method):
        self.rules = rules
        self.anchor = FirstCrossing([r.anchor for r in rules], "load")
        self.received = self.anchor.received
        self.codes = np.zeros(len(rules),int)
        self.pending = np.zeros(len(rules),int)

    def __call__(self, obs, step):
        slot = step // 12
        trigger = self.anchor(obs,step)[::5]
        actions = self.pending.copy()
        self.pending.fill(0)
        current = self.received[-1]
        x = features(slot,current,self.received[-2] if slot else current)
        for i in np.flatnonzero(trigger):
            assert actions[i] == 0 and self.codes[i] == 0
            selected = int(absolute_codes(self.anchor.codes[i], self.rules[i].choose(x[i])))
            if selected:
                response_slot, profile = divmod(selected-1,3)
                if response_slot == slot:
                    actions[i] = profile + 1
                else:
                    assert response_slot == slot + 1 and 1 <= slot <= 5
                    self.pending[i] = profile + 1
        used = actions > 0
        self.codes[used] = slot*3 + actions[used]
        return np.repeat(actions,5)


def replay(rules, method, windows):
    codes = verify_stream([r.anchor for r in rules],"load",windows)[::5]
    values = trigger_features(codes,windows)
    options = [r.choose(v) for r,v in zip(rules,values,strict=True)]
    return np.repeat(absolute_codes(codes,options),5)


def encode(rule):
    return [*encode_rule(rule.anchor),rule.column,rule.cut,rule.left,rule.right]
