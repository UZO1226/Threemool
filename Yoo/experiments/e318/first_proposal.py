"""Bind to one controller only when a portfolio member actually proposes an action."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e317"))
from router import encode, inputs, library_codes, select_gate, starting_features, training_sets
from inspection import TriggerResponse

METHODS = ("fresh", "stale", "proposals", "opening")


def features(opening, current, slot, actions, mode):
    initial = starting_features(opening)
    if mode == "opening":
        return initial
    shared = [initial, np.broadcast_to(slot, (len(current),))[:,None], actions[:,1:]]
    if mode != "proposals":
        shared.append(current if mode == "fresh" else opening[:,:2])
    return np.column_stack(shared)


def event_data(codes, windows, mode):
    clocks = np.where(codes > 0, (codes-1)//3, 7)
    event = clocks.min(axis=1)
    safe_slot = np.minimum(event, 6)
    actions = np.where((codes>0) & (clocks == event[:,None]), (codes-1)%3+1, 0)
    x = features(windows[:,0], windows[np.arange(len(windows)),safe_slot,:2], event, actions, mode)
    return event, x


def fit(history, windows, dates, stage):
    out = {m:[None]*len(dates) for m in METHODS}
    for indexes, valid, policies, codes in training_sets(history, windows, dates, stage):
        for m in METHODS:
            event, x = event_data(codes, windows[valid], m)
            active = None if m == "opening" else event < 7
            rule, _ = select_gate(policies,codes,x,history["cost"][:,valid],history["volume"][:,valid],active)
            for j in indexes:
                out[m][j] = rule
    return out


def select(rule, x):
    return rule.left if rule.column < 0 or x[rule.column] <= rule.cut else rule.right


def offline(rules, mode, windows):
    codes = np.stack([library_codes(r.policies, w[None])[0] for r,w in zip(rules,windows,strict=True)])
    event, x = event_data(codes, windows, mode)
    when = np.zeros(len(rules),dtype=int) if mode=="opening" else np.where(event<7,event,-1)
    selected = np.array([select(r,row) if t>=0 else -1 for r,row,t in zip(rules,x,when,strict=True)])
    ids = np.where(selected>=0,codes[np.arange(len(codes)),np.maximum(selected,0)],0)
    return when, selected, ids


def replay(rules, mode, windows):
    return np.repeat(offline(rules,mode,windows)[2],5)


class Portfolio:
    def __init__(self, rules, mode):
        self.rules, self.mode = rules, mode
        self.members = [TriggerResponse(group, "load") for group in zip(*(r.policies for r in rules),strict=True)]
        self.received = []
        self.codes = np.zeros(len(rules),int)
        self.selected = np.full(len(rules),-1,int)
        self.when = np.full(len(rules),-1,int)

    def __call__(self, obs, step):
        slot = step//12
        votes = np.column_stack([m(obs,step)[::5] for m in self.members])
        current = self.members[0].received[-1]
        if slot == 0:
            np.testing.assert_array_equal(obs[:,:5],np.repeat(obs[::5,:5],5,axis=0))
            self.opening = np.column_stack([current,obs[::5,0],obs[::5,2:5].max(axis=1)])
        self.received.append(np.column_stack([current,self.opening[:,2:]]))
        event = np.ones(len(votes),bool) if self.mode == "opening" else votes.any(axis=1)
        x = features(self.opening,current,slot,votes,self.mode)
        for i in np.flatnonzero(event & (self.selected<0)):
            self.selected[i] = select(self.rules[i],x[i])
            self.when[i] = slot
        act = np.where(self.selected>=0,votes[np.arange(len(votes)),np.maximum(self.selected,0)],0)
        moved = act>0
        assert (self.codes[moved]==0).all()
        self.codes[moved] = 3*slot+act[moved]
        return np.repeat(act,5)
