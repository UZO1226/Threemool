"""Rank 45-minute actions by the historical availability of a feasible continuation."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e513"))
import sequence as seq

fb = seq.fb
cal = seq.cal
PROJECT = "e516_feasible_continuations"
METHODS = ("water", "fixed", "flex", "late", "both")


def passes(delta, volume):
    # Each historical recipient has its own baseline at each horizon.
    values = delta.copy()
    values[..., 0] *= 100 / volume[:, None, :]
    return (values <= fb.prior.effect.stable.LIMIT + 1e-9).all(axis=(-1,-2))


def early_rates(masks, eligible, events):
    fixed, flex = [], []
    for h in (0, 1):
        ix = eligible[((masks[eligible] >> 1) & 1) == h]
        past = [v[:, ix] for v in events]
        fixed.append(np.min([v.mean(0) for v in past], axis=0).max())
        flex.append(min(v.any(1).mean() for v in past))
    assert np.all(np.array(fixed) <= np.array(flex)+1e-12)
    return np.array(fixed), np.array(flex)


class Study(seq.Study):
    project = PROJECT
    methods = METHODS

    def __init__(self, root, seed, pilot):
        self.success = {}
        self.audit_forecast = []
        super().__init__(root, seed, pilot)

    def build(self, case, world):
        super().build(case, world)
        for bit in (0,1):
            bank = self.banks[world, bit]
            self.success[world, bit] = passes(bank.delta, bank.volume)

    def begin(self, method, date, stage, original, x):
        if method in ("water", "late"):
            return super().begin("water", date, stage, original, x)
        bit = original % 2
        masks = seq.MASKS[seq.MASKS % 2 == bit]
        banks = [self.banks[w, bit] for w in fb.pi.WORLDS]
        forecast = self.forecast(banks, "observed", date, stage, x)
        if forecast is None:
            return original, original, original, 0
        score, _, near = forecast
        parent = cal.best(score, np.flatnonzero(np.isin(masks, fb.IDS)))
        eligible = np.flatnonzero(cal.COUNTS[masks ^ masks[parent]] <= 2)
        frozen = seq.preferred(score, eligible, parent)
        events = [self.success[w,bit][j] for w,j in zip(fb.pi.WORLDS, near)]
        default_h = (int(masks[frozen]) >> 1) & 1
        h = self.direction(method, stage, date, bit, int(masks[parent]), x, masks, eligible, events, default_h)
        choice = frozen
        if h != default_h:
            prefix = bit+2*h
            default = (int(masks[parent]) & ~3) | prefix
            choice = seq.preferred(score, eligible[masks[eligible]%4 == prefix], np.searchsorted(masks, default))
        return int(masks[parent]), int(masks[frozen]), int(masks[choice]), min(map(len,near))

    def direction(self, method, stage, date, bit, parent, x, masks, eligible, events, default_h):
        fixed, flex = early_rates(masks, eligible, events)
        rate = fixed if method == "fixed" else flex
        return default_h if rate[default_h] == rate.max() else int(rate.argmax())

    def advance(self, method, date, stage, parent, at45, n, features, row):
        if method not in ("both", "late") or not n:
            return super().advance("water", date, stage, parent, at45, n, features, row)
        prefix = at45 % 4
        bit = prefix % 2
        masks = seq.MASKS[seq.MASKS % 2 == bit]
        eligible = np.flatnonzero((masks % 4 == prefix) & (cal.COUNTS[masks ^ parent] <= 2))
        default = np.searchsorted(masks, (parent & ~3) | prefix)
        banks = [self.later[w,prefix] for w in fb.pi.WORLDS]
        forecast = self.forecast(banks, "water", date, stage, features["water"][row])
        if forecast is None:
            return int(masks[default]), 0
        score, _, donors = forecast
        freq = np.min([self.success[w,bit][near].mean(0) for w,near in zip(fb.pi.WORLDS,donors)], axis=0)
        top = eligible[freq[eligible] == freq[eligible].max()]
        chosen = seq.preferred(score,top,default) if default in top else cal.best(score,top)
        return int(masks[chosen]), min(map(len,donors))

    def assessment(self, case, stage, world, plan, decisions):
        # Labels for both unobserved continuations are joined after live() has returned its choices.
        if not decisions:
            return
        policy = {(r["day"], r["member"]): r for r in decisions}
        neutral = fb.planner.contrast.physical(case.neutral)
        effect = fb.planner.contrast.physical(case.paths[seq.MASKS]).swapaxes(0,1) - neutral[:,None]
        observed = passes(effect, neutral[...,0])
        dates = case.day.astype("datetime64[D]")
        steps = 15+6*((case.code-1)//3)
        blocked = np.array(self.study.dates[stage], dtype="datetime64[D]")
        banned = np.unique(np.r_[blocked-1, blocked, blocked+1])
        for t in np.unique(steps[case.code>0]):
            rows = np.flatnonzero((case.code>0) & (steps==t))
            inputs, _, _ = fb.observed_prefix(case, rows, t, plan)
            for r,x in zip(rows,inputs):
                log = policy[case.day[r],case.member[r]]
                if not log["neighbors"]:
                    continue
                bit = int(plan[r]) % 2
                bank = self.banks[world,bit]
                near,_ = self.neighbors(bank, "observed", dates[r], stage, x)
                past = np.flatnonzero((bank.days+1 < dates[r]) & ~np.isin(bank.days,banned))
                unique, inv, count = np.unique(bank.days[past], return_inverse=True, return_counts=True)
                masks = seq.MASKS[seq.MASKS % 2 == bit]
                for h in (0,1):
                    use = (masks % 4 == bit+2*h) & (cal.COUNTS[masks ^ log["parent"]] <= 2)
                    events = self.success[world,bit][:,use].any(1)
                    y = bool(observed[r,np.searchsorted(seq.MASKS,masks[use])].any())
                    self.audit_forecast.append(dict(stage=stage, world=world, day=case.day[r], member=case.member[r],
                                                    h=h,parent=log["parent"],at45=log["at45"],options=int(use.sum()),
                                                    near=float(events[near].mean()),past=float(np.mean(np.bincount(
                                                        inv, weights=events[past])/count)),event=y,days=len(unique)))

    def live(self, case, stage, world, plan, method):
        first = len(self.audit)
        masks, trace = super().live(case, stage, world, plan, method)
        reference = self.root/seq.PROJECT/self.study.out.name/f"{stage}_{world}_water.npz"
        if method == "water" and reference.exists():
            with np.load(reference) as prior:
                np.testing.assert_array_equal(masks, prior["mask"])
                np.testing.assert_array_equal(trace, prior["trace"])
        elif method == "flex":
            self.assessment(case,stage,world,plan,self.audit[first:])
        return masks, trace



def discrimination(table):
    counts = []
    for (seed, stage, world), g in table.groupby(["seed","stage","world"]):
        def pairs(column):
            return g.pivot(index=["day","member"],columns="h",values=column).to_numpy()
        y = pairs("event").astype(bool)
        one = y.sum(1) == 1
        early = (pairs("at45")[:,0].astype(int) >> 1) & 1
        row = dict(seed=seed,stage=stage,world=world,scored=len(y),neither=int((~y.any(1)).sum()),
                   both=int(y.all(1).sum()),one=int(one.sum()),kept=int(y[np.arange(len(y)),early][one].sum()))
        for kind in ("near","past"):
            rates = pairs(kind)[one]
            observed = y[one].argmax(1)
            tied = rates[:,0] == rates[:,1]
            row[kind+"_ties"] = int(tied.sum())
            row[kind+"_correct"] = int(((rates.argmax(1)==observed) & ~tied).sum())
        counts.append(row)
    return pd.DataFrame(counts)


def fixtures():
    masks = np.array([0,2,4,6])
    # First action zero leaves a different successful tail on each day.
    v = np.array([[1,1,0,0],[0,0,1,0]],bool)
    fixed, flex = early_rates(masks,np.arange(4),[v,v])
    np.testing.assert_array_equal(fixed,[.5,.5])
    np.testing.assert_array_equal(flex,[1.,.5])
    v = np.zeros((2,1,2,4))
    v[...,0] = -1.
    v[0,0,1,1] = 1.
    val = passes(v,np.array([[100,100],[100,201]]))
    assert not val.any()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    fixtures()
    if a.seed is not None:
        s=Study(a.root,a.seed,a.pilot)
        s.run(a.pilot)
        if not a.pilot:
            pd.DataFrame(s.audit_forecast).to_csv(s.study.out/"forecasts.csv",index=False)
    else:
        for name in ("metrics","decisions","forecasts"):
            t=pd.concat([pd.read_csv(a.root/PROJECT/f"s{i}"/f"{name}.csv").assign(seed=i) for i in range(10,15)])
            t.to_csv(HERE/f"{name}.csv",index=False)
            if name=="metrics":
                t.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
            if name=="forecasts":
                discrimination(t).to_csv(HERE/"discrimination.csv",index=False)
                for kind in ("near","past"):
                    t[kind+"_brier"]=(t[kind]-t.event.astype(int))**2
                t.groupby(["seed","stage","world"]).agg(count=("event","size"),observed=("event","mean"),
                    near_brier=("near_brier","mean"),past_brier=("past_brier","mean")).to_csv(HERE/"forecast_errors.csv")
