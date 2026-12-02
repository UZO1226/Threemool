"""Enumerate observed-count and unrestricted front/back assignments across fixed intervention dates."""
import argparse
from itertools import combinations, product
from math import comb
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"e305"))
from profile_space import HistoricalStudy, by_date, optimize, read_tables, replay_optimum, save_complete
from period_proposals import LIMIT

PROJECT = "e323_order_capacity"
STAGES = ("fit","check")


def effects(data, calendars):
    n = calendars.shape[1]
    selected = data["cost"][:,np.arange(n),calendars].sum(axis=2)
    return 100*selected[:,:,0]/data["volume"].sum(axis=1)[:,None], selected[:,:,1:]/n


def count(data, front, back, trend):
    eligible = np.flatnonzero(front!=back)
    target = int((trend[eligible]==front[eligible]).sum())
    result = {}
    for name in ("matched","free"):
        result[name] = dict(total=0,water_ok=0,positive=0,half=0,best=None)
    seen = 0
    for k in range(len(eligible)+1):
        calendars = np.tile(back,(comb(len(eligible),k),1))
        for i, assignments in enumerate(combinations(eligible,k)):
            idx = list(assignments)
            calendars[i,idx] = front[idx]
        same = (calendars==trend).all(axis=1)
        seen += same.sum()
        if same.any():
            assert k==target
        pct, water = effects(data,calendars)
        feasible = (water<=LIMIT).all(axis=(0,2))
        gain = pct.min(axis=0)
        winner = np.where(feasible,gain,-np.inf).argmax()
        for name in (("matched","free") if k==target else ("free",)):
            r = result[name]
            r["total"] += len(gain)
            r["water_ok"] += int(feasible.sum())
            r["positive"] += int((feasible & (gain>0)).sum())
            r["half"] += int((feasible & (gain>=.5)).sum())
            old = r["best"]
            if feasible[winner] and (old is None or gain[winner]>old[3]+1e-12):
                r["best"] = calendars[winner].copy(), pct[:,winner], water[:,winner], gain[winner]
    assert seen==1 and result["matched"]["total"]==comb(len(eligible),target)
    assert result["free"]["total"]==2**len(eligible)
    return result


def probe():
    n=4
    front=np.full(n,2); back=np.full(n,3); trend=np.array([2,3,3,3])
    cost=np.zeros((2,n,4,4))
    cost[:,:,2,0]=[4,2,-1,-3]
    cost[:,:,2,1]=[1,-1,0,0]
    data=dict(cost=cost,volume=np.full((2,n),100))
    counts=count(data,front,back,trend)
    for name, nfront in (("matched",1),("free",None)):
        truth=[]
        for c in product((2,3),repeat=n):
            if nfront is not None and c.count(2)!=nfront:
                continue
            water=[sum(world[i,code,1] for i,code in enumerate(c)) for world in cost]
            if max(water)<=0:
                truth.append(min(sum(world[i,code,0] for i,code in enumerate(c))/n for world in cost))
        a=counts[name]
        assert a["water_ok"]==len(truth) and a["positive"]==sum(v>0 for v in truth)
        assert a["best"][3]==max(truth)
    cost[0,:,2,1]=1
    lone=count(data,front,front,front)
    assert lone["matched"]["total"]==1 and lone["free"]["best"] is None


def run(root,seed):
    parent=root/"e322_pulse_order"/f"s{seed}"
    study=HistoricalStudy(seed,root/PROJECT)
    stats,witness=[],[]
    for stage in STAGES:
        tables=read_tables(root,seed,stage,False)
        data=by_date(tables)
        dates=pd.read_csv(parent/f"choices_{stage}.csv")
        np.testing.assert_array_equal(dates.day,data["day"])
        np.testing.assert_array_equal(dates.day,study.dates[stage])
        front,back,trend,original=[dates[col].to_numpy(int) for col in ("front","back","trend","original")]
        np.testing.assert_array_equal(dates.eligible,front!=back)
        ref=pd.read_csv(parent/f"metrics_{stage}.csv").query('method=="trend"').set_index("world").loc[["raw","refit"]]
        pct,water=effects(data,trend[None])
        np.testing.assert_allclose(pct[:,0],ref.saving_pct,rtol=0,atol=1e-9)
        np.testing.assert_allclose(water[:,0],ref[["nh","do","mean_nh4"]],rtol=0,atol=1e-9)
        groups=count(data,front,back,trend)
        allowed=np.zeros((len(dates),22),bool)
        for ids in (front,back,original):
            allowed[np.arange(len(ids)),ids]=True
        best=optimize(data["cost"],data["volume"],allowed,allow_forced=True)
        groups["flat_allowed"]=dict(total=3**int(dates.eligible.sum()),water_ok=None,positive=None,half=None,best=best)
        previous=-np.inf
        for name,r in groups.items():
            solution=r["best"]
            gain=-np.inf if solution is None else solution[3]
            assert gain+1e-7>=previous
            previous=gain
            stats.append(dict(seed=seed,stage=stage,space=name,eligible=int(dates.eligible.sum()),
                              fronts=int(((front==trend)&dates.eligible).sum()),total=r["total"],
                              water_count=r["water_ok"],positive_count=r["positive"],half_count=r["half"],
                              feasible=solution is not None,gain_pct=gain if solution is not None else np.nan,
                              positive=gain>0,half=gain>=.5))
            if solution is not None:
                ids,pct,water,_=solution
                assert allowed[np.arange(len(ids)),ids].all()
                replay_optimum(study,root,seed,stage,name,tables,ids,pct,water)
                witness.extend(dict(seed=seed,stage=stage,space=name,day=d,code=i)
                               for d,i in zip(dates.day,ids,strict=True))
    save_complete(pd.DataFrame(stats), study.out/"capacity.csv")
    save_complete(pd.DataFrame(witness,columns=["seed","stage","space","day","code"]), study.out/"witness.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    args=p.parse_args()
    probe()
    if args.seed is not None:
        run(args.root,args.seed)
    else:
        dest=args.root/PROJECT
        for name in ("capacity","witness"):
            rows=[pd.read_csv(dest/f"s{seed}"/(name+".csv")) for seed in range(10,15)]
            table=pd.concat([r for r in rows if len(r)] or rows[:1],ignore_index=True)
            save_complete(table,dest/(name+".csv"))
        capacity=pd.read_csv(dest/"capacity.csv")
        assert len(capacity)==30 and not capacity.duplicated(["seed","stage","space"]).any()
        verdict=capacity.groupby(["space","seed"])[["positive","half"]].all().groupby("space").sum().reset_index()
        save_complete(verdict,dest/"verdict.csv")
        print(verdict.to_string(index=False))
