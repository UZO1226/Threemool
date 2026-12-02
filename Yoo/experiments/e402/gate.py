"""Bound a veto of the learned continuation against a fixed cut-only action."""
import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e398"))
import magnitude as mag

capacity = mag.capacity
CUT = mag.NAMES.index("cut")


@dataclass
class Case:
    active: np.ndarray
    state: np.ndarray
    proposed: np.ndarray
    paths: np.ndarray
    neutral: np.ndarray
    cost: np.ndarray


def read(root, seed, source):
    folder = HERE.parent/source
    rules = pd.read_csv(folder/"rules.csv").query("seed==@seed").sort_values("cell")
    policy = np.array([mag.NAMES.index(a) for a in rules.choice])
    cutoff = None
    if source == "e401":
        cutoff = pd.read_csv(folder/"thresholds.csv",float_precision="round_trip").set_index("seed").loc[seed,"nh4"]
    edges,_ = mag.boundaries(root,seed)
    data = {}
    for stage,world in product(("fit","check"),("raw","refit")):
        active,labels,_,paths,neutral = mag.read(root,seed,stage,world,edges)
        z = labels["magnitude"].copy()
        with np.load(root/"e392_single_step_probe"/f"s{seed}"/stage/world/"cut.npz") as f:
            rows = np.flatnonzero(active)
            start = 6*((f["code"][rows]-1)//3)+12
            if cutoff is not None:
                nh4 = paths[0,rows,start,1].astype(np.float32).astype(float)
                z[rows] += 50*(nh4>cutoff)
            day,member = f["day"],f["member"]
        proposed = np.where(active,policy[z],0)
        if stage=="check":
            prior = pd.read_csv(folder/"decisions.csv").query("seed==@seed and world==@world")
            np.testing.assert_array_equal(prior.day,day)
            np.testing.assert_array_equal(prior.member,member)
            np.testing.assert_array_equal(prior.choice,np.array(mag.NAMES)[proposed])
        options = np.stack([paths[CUT],paths[proposed,np.arange(len(z))]])
        cost = capacity.contributions(options,neutral)
        assert not cost[~active].any()
        data[stage,world] = Case(active,z,proposed,options,neutral,cost)
    return data


def physical(case, keep):
    trace = case.paths[keep,np.arange(len(keep))]
    results = []
    for end in capacity.ENDS:
        base = capacity.report.physical(case.neutral,end).mean(0)
        delta = capacity.report.physical(trace,end).mean(0)-base
        results.append(dict(end=end,saving_pct=-100*delta[0]/base[0],**dict(zip(capacity.report.MEASURES,delta))))
    return results


def audit(case,picks,score):
    metrics = physical(case,picks)
    for row in metrics:
        assert np.all([row[k]<=v+1e-8 for k,v in zip(capacity.report.MEASURES[1:],capacity.LIMIT[1:])])
    assert min(row["saving_pct"] for row in metrics)>=score-1e-7
    return metrics


def run(root):
    bounds,metrics,decisions = [],[],[]
    for seed,source in product(range(10,15),("e399","e401")):
        data = read(root,seed,source)
        prior = pd.read_csv(HERE.parent/source/"metrics.csv").query("seed==@seed").set_index(["world","method","end"])
        labels = np.unique(np.concatenate([c.state[c.active] for c in data.values()]))
        grouped = []
        free = []
        for (stage,world),c in data.items():
            if stage=="check":
                for k,method in enumerate(("cut","rule")):
                    for row in physical(c,np.full(len(c.active),k)):
                        for m in ("saving_pct",*capacity.report.MEASURES):
                            np.testing.assert_allclose(row[m],prior.loc[(world,method,row["end"]),m],atol=1e-8,rtol=0)
            grouped.append(np.stack([c.cost[c.active&(c.state==z)].sum(0) for z in labels]))
            _,score,picks = capacity.optimize(c.cost)
            free.append(score)
            if picks is not None:
                direct = audit(c,picks,score)
                np.testing.assert_allclose(min(r["saving_pct"] for r in direct),score,atol=1e-7,rtol=0)
                metrics.extend(dict(seed=seed,source=source,mode="free",stage=stage,world=world,**r) for r in direct)
        free_bound = min(free) if all(x is not None for x in free) else None
        _,shared,pick = capacity.optimize(np.concatenate(grouped,axis=2))
        if pick is not None:
            assert free_bound is not None and shared<=free_bound+1e-7
            decisions.extend(dict(seed=seed,source=source,cell=z,keep=v) for z,v in zip(labels,pick))
            full = np.zeros(labels.max()+1,int)
            full[labels] = pick
            minima = []
            for (stage,world),c in data.items():
                p = np.zeros(len(c.active),int)
                p[c.active] = full[c.state[c.active]]
                direct = audit(c,p,shared)
                minima.extend(r["saving_pct"] for r in direct)
                metrics.extend(dict(seed=seed,source=source,mode="shared",stage=stage,world=world,**r) for r in direct)
            np.testing.assert_allclose(min(minima),shared,atol=1e-7,rtol=0)
        for mode,score in (("shared",shared),("free",free_bound)):
            bounds.append(dict(seed=seed,source=source,mode=mode,worst_pct=score,half=score is not None and score>=.5-1e-8))
    for name,data in (("bounds",bounds),("metrics",metrics),("tables",decisions)):
        pd.DataFrame(data).to_csv(HERE/(name+".csv"),index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
