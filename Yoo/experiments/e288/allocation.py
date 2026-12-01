"""Schedule a fixed multiset of airflow profiles from current and historical sensor scores."""
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"e286"))
from profiles import HistoricalStudy, STARTS, STAGES, WORLDS, evaluate, park, publish

PROJECT = "e288_profile_allocation"
MODES = ("opportunity","greedy","clock")


def probabilities(obs, head):
    z = (obs.astype(float)-head["mu"])/head["sd"]
    return softmax(z@head["matrix"][:-1]+head["matrix"][-1],axis=1)


def apportion(profiles):
    """Round average daily counts by largest remainders, retaining original profile order for ties."""
    n, slots = profiles.shape
    assert n and ((profiles>=0) & (profiles<4)).all()
    totals = np.bincount(profiles.ravel(),minlength=4)
    quota, remainder = np.divmod(totals,n)
    order = np.argsort(-remainder,kind="stable")
    quota[order[:slots-quota.sum()]] += 1
    assert quota.sum()==slots
    return quota


def plan(scores, quota):
    slots, samples, options = scores.shape
    assert samples>0 and options==len(quota) and slots==quota.sum() and np.isfinite(scores).all()
    shape = tuple(quota+1)
    values = np.zeros(shape)
    bonus = np.full((*shape,options),-np.inf)
    for remaining in np.ndindex(shape):
        slots_left = sum(remaining)
        if slots_left == 0:
            continue
        for action in np.flatnonzero(remaining):
            next_counts = list(remaining)
            next_counts[action] -= 1
            bonus[remaining][action] = values[tuple(next_counts)]
        t = slots-slots_left
        values[remaining] = np.max(scores[t]+bonus[remaining],axis=1).mean()
    return values, bonus


class Schedule:
    def __init__(self, mode, quota, scores, head, n, bonus):
        self.mode, self.head, self.bonus = mode, head, bonus
        self.observations = []
        self.mean = scores.mean(axis=1)
        self.remaining = np.tile(quota,(n,1))

    def __call__(self, obs, t):
        self.observations.append(obs.copy())
        slot = t//12
        assert (self.remaining.sum(axis=1) == len(self.mean)-slot).all()
        current = self.mean[slot] if self.mode=="clock" else probabilities(obs,self.head)
        if self.mode=="greedy":
            continuation = np.where(self.remaining>0,0.,-np.inf)
        else:
            continuation = self.bonus[tuple(self.remaining.T)]
        ids = (current+continuation).argmax(axis=1)
        self.remaining[np.arange(len(ids)),ids] -= 1
        assert (self.remaining>=0).all()
        return ids


def fit(root, study, head):
    blocks, choices = [], []
    dates = study.dates["fit"]
    episodes = park.choices.old.all_episodes(dates,5)
    for world in WORLDS:
        scores = []
        def collect(obs,t):
            assert t==STARTS[len(scores)]
            p = probabilities(obs,head)
            scores.append(p)
            return p.argmax(axis=1)
        trace = evaluate(study,study.envs[world],episodes,"soft_raw",head,select_profile=collect)
        parent = root/"e286_paired_profiles"/f"s{study.seed}/fit"/world/"soft_raw.npz"
        with np.load(parent) as original:
            for key in trace:
                np.testing.assert_array_equal(trace[key],original[key])
        blocks.append(np.stack(scores))
        choices.append(trace["profile"])
    scores = np.concatenate(blocks,axis=1)
    profiles = np.concatenate(choices)
    np.testing.assert_array_equal(scores.argmax(axis=2).T,profiles)
    quota = apportion(profiles)
    publish(study.out/"calibration.npz", scores=scores, profiles=profiles, quota=quota,
            day=np.tile([d for d,_ in episodes],len(WORLDS)),
            member=np.tile([m for _,m in episodes],len(WORLDS)),world=np.repeat(WORLDS,len(episodes)))
    return scores,quota


def run_schedule(study,env,episodes,mode,head,scores,quota,bonus,limit=None):
    chooser = Schedule(mode,quota,scores,head,len(episodes),bonus)
    trace = evaluate(study,env,episodes,"soft_raw",head,limit=limit,select_profile=chooser)
    trace["decision_obs"] = np.stack(chooser.observations,axis=1)
    if limit is None:
        assert not chooser.remaining.any()
        counts = np.stack([(trace["profile"]==j).sum(axis=1) for j in range(len(quota))],axis=1)
        np.testing.assert_array_equal(counts, np.tile(quota,(len(episodes),1)))
    return trace
