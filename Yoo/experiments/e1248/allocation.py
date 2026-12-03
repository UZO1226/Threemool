"""Score deployable morning grouping and upper bounds on the same daily closed loops."""
from pathlib import Path
import os
import json
import itertools

import numpy as np
import pandas as pd
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
ROOT = Path("/home/jio/fcsrl_src/results")
OUT = Path(os.getenv("E1248_OUT", ROOT/"e1248"))
WORLDS = ("v11", "past148")
ARMS = ("original", "projected", *(f"control_{i}" for i in range(8)))
TOL = 1e-8


def context():
    train = json.loads((HERE.parent/"e30/data_manifest.json").read_text())["splits"]["train"]
    dates = train[148:161] + train[168:188]
    table = pd.read_pickle(ROOT/"e139/main/prefix148/prepared/data.pkl")["data"]
    first = np.array([table.loc[day].sort_index().nh4.iloc[0] for day in dates])
    assert np.isfinite(first).all() and len(set(dates)) == 33
    cutoff = float(np.median(first[:16]))
    return dates, first, cutoff


def daily(period, seed, dates):
    blocks = []
    for world in WORLDS:
        if period == "early":
            file = ROOT/f"e1247/early_{world}_{seed}.npz"
        else:
            file = ROOT/f"e1246/{world}_{seed}.npz"
        with np.load(file) as z:
            assert list(zip(z["day"], z["member"])) == list(itertools.product(dates,range(5)))
            assert tuple(z["arms"]) == (ARMS if period=="early" else ARMS[1:])
            v = z["values"]
        if period == "late":
            with np.load(ROOT/f"e1242/{world}_{seed}.npz") as ref:
                assert list(zip(ref["day"], ref["member"])) == list(itertools.product(dates,range(5)))
                v = np.concatenate((ref["values"][:1], v))
        assert v.shape == (10,len(dates)*5,95,3)
        levels = np.stack((v[...,0].sum(2)/4, (v[...,1]>4).sum(2)*15, (v[...,2]>2).sum(2)*15),axis=-1)
        levels = levels.reshape(10,len(dates),5,3).mean(2).transpose(1,0,2)
        diff = levels - levels[:,:1]
        diff[:,:,0] *= 100/levels[:,0,0].mean()
        blocks.append(diff)
    return np.stack(blocks)


def solve(change, group, n_groups):
    # Aggregate contributions, retaining the actual frequency of each group.
    sums = np.stack([change[:,group==k].sum(1)/len(group) for k in range(n_groups)],axis=1)
    costs = sums.transpose(0,3,1,2).reshape(6,-1)
    size = costs.shape[1]
    fit = linprog(np.r_[np.zeros(size),1.],
                  A_ub=np.column_stack((costs,[-1.,0.,0.]*2)), b_ub=np.zeros(6),
                  A_eq=np.column_stack((np.repeat(np.eye(n_groups),10,axis=1),np.zeros(n_groups))),
                  b_eq=np.ones(n_groups), bounds=[(0,1)]*size+[(None,None)],method="highs-ds",
                  options={"primal_feasibility_tolerance":1e-10,"dual_feasibility_tolerance":1e-10})
    if not fit.success:
        raise RuntimeError(fit.message)
    weights=fit.x[:-1].reshape(n_groups,10).copy()
    for k in range(n_groups):
        if fit.fun >= -TOL or not (group==k).any():
            weights[k] = np.eye(10)[0]
    return weights


def score(change, group, weights):
    return np.einsum("wdak,da->wk",change,weights[group])/len(group)


def run():
    dates, first, cutoff = context()
    groups = (first>cutoff).astype(int)
    pd.DataFrame(dict(day=dates, first_nh=first, cutoff=cutoff, high=groups)).to_csv(OUT/"context.csv",index=False)
    weights_rows, results = [], []
    def record(seed, method, weights, group, change, period):
        for w, (air,nh,do) in zip(WORLDS,score(change,group,weights)):
            results.append((seed,method,period,w,-air,nh,do,-air>=1-TOL and max(nh,do)<=TOL))
    for seed in range(8):
        x = daily("early",seed,dates[:16])
        p = solve(x,groups[:16],2)
        with np.load(ROOT/f"e1247/selection_{seed}.npz") as ref:
            base = ref["weights"][1:2]
        np.savez(OUT/f"fit_{seed}.npz", morning=p, fixed=base, cutoff=cutoff)
        for method,weights,label in (("fixed",base,np.zeros(16,int)),("morning",p,groups[:16])):
            record(seed,method,weights,label,x,"early")
    for seed in range(8):
        x=daily("late",seed,dates[16:])
        labels=groups[16:]
        fixed=np.zeros(len(labels),int)
        distinct=np.arange(len(labels))
        with np.load(OUT/f"fit_{seed}.npz") as z:
            fits=[("fixed",z["fixed"],fixed),("morning",z["morning"],labels)]
        fits.extend((name,solve(x,grp,count),grp) for name,grp,count in
                    (("oracle_fixed",fixed,1),("oracle_morning",labels,2),("oracle_day",distinct,len(labels))))
        for method,weights,label in fits:
            record(seed,method,weights,label,x,"late")
            for group,w in enumerate(weights):
                weights_rows.extend((seed,method,group,arm,v) for arm,v in zip(ARMS,w))
    pd.DataFrame(results,columns="seed method period world saving_pct nh_diff do_diff success".split()).to_csv(OUT/"scores.csv",index=False)
    pd.DataFrame(weights_rows,columns="seed method group arm weight".split()).to_csv(OUT/"weights.csv",index=False)


if __name__=="__main__":
    test=np.zeros((2,2,10,3))
    test[:,0,1,0]=-2
    test[:,1,2,0]=-2
    for g,n,expected in [(np.zeros(2,int),1,-1),(np.arange(2),2,-2)]:
        np.testing.assert_allclose(score(test,g,solve(test,g,n))[:,0],expected)
    OUT.mkdir(parents=True,exist_ok=False)
    run()
