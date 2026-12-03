"""Commit the 60-minute dose or preserve the option to react at 75 minutes."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e527 import guard

seq, fb = guard.seq, guard.fb
PROJECT = "e530_observed_last_command"
METHODS = ("baseline", "flow", "water", "one", "both")


def features(x, flow, change):
    delivered = np.concatenate((x, np.asarray(flow)[..., None]), axis=-1)
    return {"flow": delivered, "water": np.concatenate((delivered, change), axis=-1)}


class Study(guard.Study):
    project = PROJECT
    methods = METHODS

    def __init__(self, root, seed, pilot):
        self.last_banks = {}
        self.final_cache = {}
        self.lookahead_cache = {}
        super().__init__(root, seed, pilot)

    def build(self, case, world):
        super().build(case, world)
        rows = np.flatnonzero(case.code)
        step = 16 + 6*((case.code[rows]-1)//3)
        for prefix in range(8):
            bank = self.later[world, prefix % 4]
            third = case.paths[prefix, rows, step]
            before = fb.water(case.sensors[3 + prefix % 4, rows]).astype(float)
            change = third[:,1:].astype(np.float32).astype(float) - before
            x = features(bank.x["water"], third[:,0], change)
            self.last_banks[world, prefix] = fb.Bank(bank.days, x, bank.delta, bank.volume)

    def begin(self, method, date, stage, original, x):
        return super().begin("both", date, stage, original, x)

    def final(self, kind, date, stage, parent, default, x):
        prefix = default % 8
        masks = seq.MASKS[seq.MASKS % 2 == prefix % 2]
        eligible = np.flatnonzero((masks % 8 == prefix) & (seq.cal.COUNTS[masks ^ parent] <= 2))
        if len(eligible) <= 1:
            assert masks[eligible].item() == default
            return default
        key = kind, date, stage, parent, default, tuple(x)
        if key not in self.final_cache:
            banks = [self.last_banks[w, prefix] for w in fb.pi.WORLDS]
            forecast = self.forecast(banks, kind, date, stage, x)
            best = default if forecast is None else masks[seq.preferred(
                forecast[0], eligible, np.searchsorted(masks, default))]
            self.final_cache[key] = int(best)
        return self.final_cache[key]

    def assess60(self, method, date, stage, parent, prefix, x, old):
        allowed = seq.MASKS[(seq.MASKS % 4 == prefix) & (seq.cal.COUNTS[seq.MASKS ^ parent] <= 2)]
        other = allowed[(allowed & 4) != (old & 4)]
        if method == "one":
            other = other[(other & 8) == (old & 8)]
        if not len(other):
            return None
        pending = old ^ 4 if old ^ 4 in other else int(other[0])
        costs, volume = [], []
        for world in fb.pi.WORLDS:
            bank = self.later[world, prefix]
            near, _ = self.neighbors(bank, "water", date, stage, x)
            volume.append(bank.volume[near].mean(0))
            candidates = []
            for default in (old, pending):
                after = self.last_banks[world, default % 8]
                masks = seq.MASKS[seq.MASKS % 2 == prefix % 2]
                choices = [default if method == "one" and default != old else
                           self.final("water", after.days[i], stage, parent, default, after.x["water"][i])
                           for i in near]
                candidates.append(bank.delta[near, np.searchsorted(masks, choices)].mean(0))
            costs.append(candidates)
        return pending, np.array(costs), np.array(volume)

    def advance(self, method, date, stage, parent, at45, n, observed, row):
        if not n:
            return at45, 0
        x = observed["water"][row]
        prefix = at45 % 4
        old, count = self.robust_finish(stage, date, parent, prefix, x)
        if method not in ("one", "both") or not count:
            return old, count
        cache_key = method, date, stage, parent, prefix, tuple(x)
        if cache_key not in self.lookahead_cache:
            assessment = self.assess60(method, date, stage, parent, prefix, x, old)
            pick = old
            if assessment is not None:
                pending, costs, volume = assessment
                score = seq.cal.scores(costs, volume)
                pick = (old, pending)[seq.preferred(score, np.arange(2), 0)]
            self.lookahead_cache[cache_key] = pick
        return self.lookahead_cache[cache_key], count

    def finalize75(self, method, date, stage, parent, at45, at60, n, x60, flow, change):
        if not n or method == "baseline":
            return at60
        if method == "one":
            old, _ = self.robust_finish(stage, date, parent, at45 % 4, x60)
            if old % 8 != at60 % 8:
                return at60
        kind = "flow" if method == "flow" else "water"
        return self.final(kind, date, stage, parent, at60, features(x60, flow, change)[kind])

    def live(self, case, stage, world, plan, method):
        picks, trace = seq.Study.live(self, case, stage, world, plan, method)
        if method == "baseline":
            with np.load(self.root/guard.PROJECT/self.study.out.name/f"{stage}_{world}_both.npz") as f:
                np.testing.assert_array_equal(picks, f["mask"])
                np.testing.assert_array_equal(trace, f["trace"])
        return picks, trace


def collect(root):
    def table(name):
        return pd.concat([pd.read_csv(root/PROJECT/f"s{s}"/f"{name}.csv", float_precision="round_trip").assign(seed=s)
                          for s in range(10,15)])
    metrics, log = table("metrics"), table("decisions")
    metrics.to_csv(HERE/"metrics.csv",index=False)
    log.to_csv(HERE/"decisions.csv",index=False)
    guard.verify(root,HERE,PROJECT,METHODS,[("baseline",m) for m in METHODS[1:]])
    guard.six_conditions(metrics).to_csv(HERE/"six_conditions.csv",index=False)
    metrics.groupby(["seed","method","stage"]).half.all().unstack().to_csv(HERE/"by_seed.csv")
    changes = []
    for (seed,stage,world),group in log.groupby(["seed","stage","world"]):
        base = group[group.method=="baseline"].set_index(["day","member"]).sort_index()
        with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as f:
            paths, day, member, code = (f[k] for k in ("paths","day","member","code"))
        r = np.flatnonzero(code)
        order = list(zip(day[r],member[r]))
        base = base.loc[order]
        for m,ds in group.groupby("method"):
            d = ds.set_index(["day","member"]).loc[order]
            np.testing.assert_array_equal(d[["at45","second_flow"]],base[["at45","second_flow"]])
            np.testing.assert_array_equal(d.chosen%8,d.at60%8)
            t = d.step60.to_numpy()
            np.testing.assert_allclose(paths[d.chosen,r,t,0],d.third_flow,atol=1e-8,rtol=0)
            change = paths[d.chosen,r,t,1:].astype(np.float32).astype(float)-paths[d.chosen,r,t-1,1:].astype(np.float32).astype(float)
            np.testing.assert_allclose(change,d[["last_nh","last_do"]],atol=1e-8,rtol=0)
            if m in ("flow","water"):
                np.testing.assert_array_equal(d.at60,base.at60)
            diff = d.chosen.to_numpy() ^ base.chosen.to_numpy()
            if m == "one":
                assert np.isin(diff,[0,4,8]).all()
            changes.append(dict(seed=seed,stage=stage,world=world,method=m,
                                edits60=int(((diff&4)!=0).sum()),edits75=int(((diff&8)!=0).sum()),
                                both=int((diff==12).sum()),physical60=int((paths[d.chosen,r,t,0]!=paths[base.chosen,r,t,0]).sum()),
                                physical75=int((paths[d.chosen,r,t+1,0]!=paths[base.chosen,r,t+1,0]).sum())))
    pd.DataFrame(changes).to_csv(HERE/"changes.csv",index=False)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    if a.seed is None:
        collect(a.root)
    else:
        Study(a.root,a.seed,a.pilot).run(a.pilot)
