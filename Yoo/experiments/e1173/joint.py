"""Matched simulated day comparisons with a state-independent pair of lotteries."""
import importlib.util
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
ROOT = Path("/home/jio/fcsrl_src/results")
OUT = Path(os.environ.get("E1173_OUT", ROOT/"e1173"))
TABLES = Path(os.environ.get("E1173_TABLES", HERE))
spec = importlib.util.spec_from_file_location("calendar_stats", HERE.parent/"e1121/report.py")
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)
PAIRS = [("F","H"),("F","N"),("N","U")]
FIELDS = ["win","loss","neither","net","min_net","max_net"]


def read_paths():
    metrics = []
    for fit in range(113101,113109):
        with np.load(ROOT/f"e1131/dev_{fit}.npz") as nz, np.load(ROOT/f"e1132/fit_{fit}.npz") as uz:
            np.testing.assert_array_equal(nz["day"],uz["dev_raw_days"])
            np.testing.assert_array_equal(nz["trace"][[0]],uz["dev_raw_trace"][:1])
            if metrics:
                np.testing.assert_array_equal(days,nz["day"])
                np.testing.assert_array_equal(arms[:16],nz["arm"])
            days = nz["day"]
            arms = np.r_[nz["arm"],np.repeat("U",7)]
            x = np.concatenate([nz["trace"],uz["u"]])
            assert x.shape == (23,135,95,3) and np.isfinite(x).all()
            air, nh, do = np.moveaxis(x,-1,0)
            v = np.stack([air.sum(-1)*.25,nh.mean(-1),(nh>4).sum(-1)*15,(do>2).sum(-1)*15],axis=-1)
            np.testing.assert_allclose(v[:16],nz["metrics"],rtol=1e-13)
            metrics.append(v.reshape(23,27,5,4))
    return np.stack(metrics,axis=1),days,arms


def mix(air,ids,budget):
    saving = 100*(1-air[ids]/air[0])
    hits = np.flatnonzero(saving>=budget)
    if not len(hits):
        return None
    i = hits[0]
    p = (budget-saving[i-1])/(saving[i]-saving[i-1])
    np.testing.assert_allclose((1-p)*air[ids[i-1]]+p*air[ids[i]],air[0]*(1-budget/100))
    return ids[i-1],ids[i],p


def wins(a,b):
    return (a[...,0]<b[...,0]-1e-6) & (a[...,2]<=b[...,2]) & (a[...,3]<=b[...,3])


def lp_bounds(c,p,q):
    constraints = [[1,1,1,1],[0,0,1,1],[0,1,0,1]]
    limits = []
    for sign in (1,-1):
        sol = linprog(sign*c,A_eq=constraints,b_eq=[1,p,q],bounds=(0,None),method="highs")
        assert sol.success
        limits.append(sign*sol.fun)
    return limits


def main():
    values,days,arms = read_paths()
    weights = stats.weights(days)
    daily = values.mean(axis=(1,3))
    ids = {a:np.r_[0,np.flatnonzero(arms==a)] for a in "FHNU"}
    old = pd.read_csv(HERE.parent/"e1132/matched.csv").set_index(["budget","arm","metric"])

    @lru_cache(None)
    def counts(i,j):
        return np.stack([wins(values[i],values[j]).mean(axis=(0,2)),
                         wins(values[j],values[i]).mean(axis=(0,2))],axis=1)

    OUT.mkdir(parents=True,exist_ok=True)
    TABLES.mkdir(parents=True,exist_ok=True)
    rows = []
    for budget in (1.,1.5):
        score = np.full((400,3,6),np.nan)
        settings = np.full((400,3,6),np.nan)
        original = np.full((400,2,3),np.nan)
        for b,w in enumerate(weights):
            arm_means = np.einsum("d,adk->ak",w,daily)
            selected = {a:mix(arm_means[:,0],indices,budget) for a,indices in ids.items()}
            for ai,a in enumerate("NU"):
                if selected[a] is not None:
                    lo,hi,p = selected[a]
                    original[b,ai] = ((1-p)*arm_means[lo]+p*arm_means[hi]-arm_means[0])[1:]
            for k,(a,ref) in enumerate(PAIRS):
                if selected[a] is None or selected[ref] is None:
                    continue
                al,ah,p = selected[a]
                bl,bh,q = selected[ref]
                settings[b,k] = [al,ah,p,bl,bh,q]
                freq = np.stack([w@counts(i,j) for i in (al,ah) for j in (bl,bh)])
                diff = freq[:,0]-freq[:,1]
                def mass(t):
                    return np.array([1-p-q+t,q-t,p-t,t])
                win,loss = mass(p*q)@freq
                endpoints = sorted(mass(t)@diff for t in (max(0,p+q-1),min(p,q)))
                if b in (0,1,100,399):
                    np.testing.assert_allclose(endpoints,lp_bounds(diff,p,q),atol=1e-10)
                assert endpoints[0]-1e-12 <= win-loss <= endpoints[1]+1e-12 and win+loss <= 1+1e-12
                score[b,k] = [win,loss,1-win-loss,win-loss,*endpoints]
        for ai,a in enumerate("NU"):
            for j,name in enumerate(("nh","nh_minutes","do_minutes")):
                np.testing.assert_allclose(stats.summary(original[:,ai,j]),old.loc[(budget,a,name)].values,atol=1e-9)
        for k,(a,ref) in enumerate(PAIRS):
            for j,field in enumerate(FIELDS):
                rows.append([budget,a,ref,field,*stats.summary(score[:,k,j])])
        np.savez_compressed(OUT/f"budget_{budget:g}.npz",score=score,settings=settings,weight=weights,
                            day=days,arms=arms,fields=FIELDS,pairs=PAIRS)
    pd.DataFrame(rows,columns=["budget","arm","ref","metric","point","lo","hi","draws"]).to_csv(TABLES/"summary.csv",index=False)
    print("Path metrics, N/U archived means and intervals, air budgets and coupling LP checks passed.")


if __name__=="__main__":
    main()
