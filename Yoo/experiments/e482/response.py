"""Apply the same load and process-response partitions to both simulated plants."""
import argparse
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e479"))
import allocation
spec = importlib.util.spec_from_file_location('load_regret_policy', HERE.parent/'e479'/'control.py')
control = importlib.util.module_from_spec(spec)
spec.loader.exec_module(control)

base = control.base
PROJECT = "e482_load_response_control"
METHODS = ("load", "nh", "joint", "quartile")


def group(method, loads, nh, edges):
    if method == "nh":
        return (nh > 0).astype(int)
    high = np.searchsorted(edges, loads, side="right")
    if method == "joint":
        return 2*high + (nh > 0)
    return high


def fit(groups, size, banks, rows):
    n = len(rows)
    actions = allocation.assignments(size, len(base.direct.IDS))
    values = []
    for g,b in zip(groups,banks):
        delta = b.history.delta[rows].copy()/n
        delta[...,0] *= 100/b.history.neutral[rows,:,0].mean(0)
        blocks = np.stack([delta[g==i].sum(0) for i in range(size)])
        values.append(blocks[np.arange(size), actions].sum(1))
    scores = np.stack(values,axis=1)
    violation = np.maximum((scores-allocation.LIMIT)/allocation.UNIT,0).max(axis=(1,2,3))
    worst_air = scores[...,0].max(axis=(1,2))
    chosen = allocation.best(violation,worst_air,np.zeros(len(actions)))
    rule = actions[chosen]
    for g,b,expected in zip(groups,banks,scores[chosen]):
        actual = b.history.delta[rows,rule[g]].mean(0)
        actual[:,0] *= 100/b.history.neutral[rows,:,0].mean(0)
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-8)
    return base.direct.IDS[rule]


class Decision:
    def __init__(self,reader,method,edges,rule):
        self.reader, self.method, self.edges, self.rule = reader, method, edges, rule

    def predict(self, x):
        v = self.reader(int(x[0,0]))
        i = group(self.method,np.array([v[1]*v[2]]),x[:,1],self.edges)
        return self.rule[i]


class Feedback(control.Regret):
    def build(self, case):
        bank = super().build(case)
        sample = base.direct.extract(case)
        bank.nh = sample.x[:,0]
        return bank

    def learn(self,banks,rows,stage,day):
        h = banks[0].history
        np.testing.assert_array_equal(h.day,banks[1].history.day)
        np.testing.assert_array_equal(h.active,banks[1].history.active)
        active = h.active[rows]
        loads = banks[0].daily[rows,1]*banks[0].daily[rows,2]
        np.testing.assert_array_equal(loads,banks[1].daily[rows,1]*banks[1].daily[rows,2])
        dates,first = np.unique(h.day[rows][active],return_index=True)
        models = {}
        for method in METHODS:
            sample = loads[active][first]
            edges = np.array([])
            if len(sample)>=2 and method!="nh":
                edges = allocation.boundaries(sample) if method=="quartile" else np.array([np.median(sample)])
            size = {"load":len(edges)+1,"quartile":len(edges)+1,"nh":2,"joint":2*(len(edges)+1)}[method]
            if len(dates)<2:
                rule = np.zeros(size,int)
            else:
                groups = [np.where(active,group(method,loads,b.nh[rows],edges),0) for b in banks]
                rule = fit(groups,size,banks,rows)
            self.fits.append(dict(day=str(day),stage=stage,method=method,active_days=len(dates),
                                  last_day=str(h.day[rows].max()) if len(rows) else "",
                                  edges=" ".join(map(str,edges)),rule=" ".join(map(str,rule))))
            models[method] = Decision(self.reader(day),method,edges,rule)
        return models

    def live(self,study,case,stage,world,dyn,banks,method,selector):
        days = np.unique(case.day.astype("datetime64[D]"))
        banned = np.unique(np.r_[days-1,days,days+1])
        history = banks[0].history.day
        if stage not in self.plans:
            self.plans[stage] = {d:self.learn(banks,np.flatnonzero((history+1<d)&~np.isin(history,banned)),stage,d)
                                 for d in days}
        def measured(t,obs,x):
            return np.column_stack((np.full(len(obs),t),x[:,0]))
        ids,trace = base.direct.live(study,case,stage,world,self.plans[stage],method,measured)
        if method=="quartile":
            path = study.out.parent.parent/control.PROJECT/study.out.name/f"{stage}_{world}_maximin.npz"
            with np.load(path) as earlier:
                np.testing.assert_array_equal(ids,earlier["mask"])
                np.testing.assert_array_equal(trace,earlier["trace"])
        return ids,trace,None,[]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if a.seed is None:
        for name in ("metrics","rules"):
            parts=[pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv").assign(seed=s) for s in range(10,15)]
            result=pd.concat(parts,ignore_index=True)
            result.to_csv(HERE/f"{name}.csv",index=False)
            if name=="metrics":
                result.query("endpoint in ['day','carry']").groupby(["seed","method","stage"]).half.all().unstack().to_csv(
                    HERE/"by_seed.csv")
    else:
        study=base.planner.prior.pi.HistoricalStudy(a.seed,a.root/PROJECT)
        policy=Feedback(study,a.root,a.smoke)
        base.shrink.run(a.root,a.seed,a.smoke,build=policy.build,project_name=PROJECT,methods=METHODS,
                        audit_baseline=True,live=policy.live,study=study)
        if not a.smoke:
            pd.DataFrame(policy.fits).to_csv(study.out/"rules.csv",index=False)
