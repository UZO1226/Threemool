"""Learn separate NH4 and DO permissions for a finite, guarded recovery trial."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e378"))
import directions
physical = directions.old.scores.physical
NAMES = ("off","cut","raise","both")
METHODS = ("separate","together")


@dataclass
class Cell:
    day: np.ndarray
    member: np.ndarray
    active: np.ndarray
    sensor: np.ndarray
    trace: np.ndarray
    delta: np.ndarray
    base: np.ndarray


def read(root,seed,stage,world):
    d,m,codes,arms = directions.load(root,seed,stage,world)
    trace = np.stack([arms[n] for n in NAMES])
    start = np.where(codes>0,6*((codes-1)//3)+12,120)
    sensor = trace[0,np.arange(len(d)),start-1,1:].astype(np.float32).astype(float)
    costs = np.stack([[physical(x,end) for end in (95,120)] for x in trace]).transpose(0,2,1,3)
    return Cell(d,m,codes>0,sensor,trace,costs-costs[0],costs[0])


def grid(x):
    v = np.unique(x)
    return np.r_[-np.inf,v[:-1]+(v[1:]-v[:-1])/2,np.inf]


def actions(cell,mask,threshold,method):
    enabled = cell.active[mask]
    cut,raise_flow = (cell.sensor[mask]<=threshold).T & enabled
    if method=="together":
        return 3*(cut & raise_flow).astype(int)
    return cut.astype(int)+2*raise_flow.astype(int)


def frontier(cell,mask,grids):
    eligible = mask & cell.active
    nh,do = (np.searchsorted(g,x) for g,x in zip(grids,cell.sensor[eligible].T))
    n,m = map(len,grids)
    cut,up,both = cell.delta[1:,eligible]
    # Prefix sums give the effects of all paths admitted by both thresholds.
    def joint(delta):
        hist=np.zeros((n,m,2,4))
        np.add.at(hist,(nh,do),delta)
        return hist.cumsum(axis=0).cumsum(axis=1)
    a,b=np.zeros((n,2,4)),np.zeros((m,2,4))
    np.add.at(a,nh,cut)
    np.add.at(b,do,up)
    return {"together":joint(both), "separate":a.cumsum(0)[:,None]+b.cumsum(0)[None,:]+joint(both-cut-up)}


def scores(totals,base):
    safe=(totals[...,1:]<=[0.,0.,.05*len(base)]).all(axis=(-1,-2))
    pct=(-100*totals[...,0]/base[:,:,0].sum(axis=0)).min(axis=-1)
    return np.where(safe,pct,-np.inf)


def fit(cases):
    x=np.concatenate([c.sensor[mask & c.active] for c,mask in cases])
    grids=[grid(x[:,j]) for j in (0,1)]
    worst={m:np.full(tuple(map(len,grids)),np.inf) for m in METHODS}
    for c,mask in cases:
        totals=frontier(c,mask,grids)
        for method in METHODS:
            # Check both constants and an interior pair against direct branch assignment.
            for i,j in ((0,0),(-1,-1),(len(grids[0])//2,len(grids[1])//2)):
                pick=actions(c,mask,(grids[0][i],grids[1][j]),method)
                exact=c.delta[pick,np.flatnonzero(mask)].sum(0)
                np.testing.assert_allclose(totals[method][i,j],exact,atol=1e-7,rtol=0)
            worst[method]=np.minimum(worst[method],scores(totals[method],c.base[mask]))
    selected={}
    for method,values in worst.items():
        i,j=np.unravel_index(np.argmax(values),values.shape)
        threshold=(grids[0][i],grids[1][j])
        exact=min(float(scores(c.delta[actions(c,mask,threshold,method),np.flatnonzero(mask)].sum(0),
                        c.base[mask])) for c,mask in cases)
        np.testing.assert_allclose(values[i,j],exact,atol=1e-8,rtol=0)
        selected[method]=(threshold,exact)
    return selected


def measure(cell,picks,method,key):
    rows=[]
    n=len(picks)
    freq=np.bincount(picks[cell.active],minlength=4)/max(1,cell.active.sum())
    expected=(cell.delta[:,cell.active].sum(axis=1)*freq[:,None,None]).sum(0)/n
    for name in ("rule","matched",*NAMES):
        if name=="matched":
            diff=expected
        else:
            chosen=picks if name=="rule" else np.where(cell.active,NAMES.index(name),0)
            trace=cell.trace[chosen,np.arange(n)]
            diff=np.stack([physical(trace,e).mean(0) for e in (95,120)])-cell.base.mean(0)
            np.testing.assert_allclose(diff,cell.delta[chosen,np.arange(n)].mean(0),atol=1e-8,rtol=0)
        for h,end in enumerate((95,120)):
            pct=-100*diff[h,0]/cell.base[:,h,0].mean()
            safe=(diff[h,1:]<=[0.,0.,.05]).all()
            rows.append(dict(**key,method=method,arm=name,end=end,**dict(zip(directions.old.scores.MEASURES,diff[h])),
                             saving_pct=pct,safe=safe,half=safe and pct>=.5))
    return rows


def run(root):
    upper=pd.read_csv(directions.HERE/"by_seed.csv").query("menu=='all' and mode=='paired_member'")
    if len(upper)!=10 or upper.groupby('seed').half.all().sum()<4:
        raise ValueError("The historical action set did not clear the four-seed entry criterion.")
    records,metrics,decisions=[],[],[]
    for seed in range(10,15):
        data={st:{w:read(root,seed,st,w) for w in ("raw","refit")} for st in ("fit","check")}
        train=data["fit"]
        weeks=pd.DatetimeIndex(train["raw"].day).to_period("W").astype(str).to_numpy()
        assert len(set(weeks))==12
        for stage,cells in data.items():
            np.testing.assert_array_equal(cells['raw'].day,cells['refit'].day)
            picks={(w,m):np.full(len(c.day),-1,int) for w,c in cells.items() for m in METHODS}
            for fold in sorted(set(weeks)) if stage=="fit" else ["all"]:
                keep=weeks!=fold
                target=~keep if stage=="fit" else np.ones(len(cells["raw"].day),bool)
                assert set(train["raw"].day[keep]).isdisjoint(cells["raw"].day[target])
                policies=fit([(c,keep) for c in train.values()])
                for method,(threshold,value) in policies.items():
                    records.append(dict(seed=seed,stage=stage,fold=fold,method=method,nh4=threshold[0],
                                        max_do=threshold[1],worst_pct=value))
                    for w,c in cells.items():
                        picks[w,method][target]=actions(c,target,threshold,method)
            for (world,method),arr in picks.items():
                c=cells[world]
                assert (arr>=0).all() and not arr[~c.active].any()
                key=dict(seed=seed,stage=stage,world=world)
                metrics.extend(measure(c,arr,method,key))
                decisions.extend(dict(**key,method=method,day=day,member=m,action=NAMES[a])
                                 for day,m,a in zip(c.day,c.member,arr))
        pooled=fit([(c,np.ones(len(c.day),bool)) for cells in data.values() for c in cells.values()])
        for method,(threshold,value) in pooled.items():
            records.append(dict(seed=seed,stage="pooled",fold="all",method=method,nh4=threshold[0],
                                max_do=threshold[1],worst_pct=value))
        print(seed,"verified",flush=True)
    frame=pd.DataFrame(metrics)
    frame.groupby(["method","arm","seed","stage"]).half.all().to_csv(HERE/"by_seed.csv")
    for name,rows in (("rules",records),("metrics",metrics),("decisions",decisions)):
        pd.DataFrame(rows).to_csv(HERE/(name+".csv"),index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
