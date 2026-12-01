"""Compute day-level simultaneous constraints and paired information contrasts."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from shared_schedule import metrics

ARMS = ("common","perfect","lag","fixed90","fixed100")


def load(root,w):
    files = root/"e224"/w
    with np.load(files/"lag.npz") as z:
        dates = z["day"][::5]
    archives = []
    for j in (0,1):
        with np.load(files/f"common{j}.npz") as z:
            archives.extend(zip(z["day"],z["trace"],z["found"],z["selected"],z["checkpoints"].T))
    archives.sort(key=lambda item:item[0])
    np.testing.assert_array_equal(dates,[entry[0] for entry in archives])
    common = np.stack([entry[1] for entry in archives])
    found = np.array([entry[2] for entry in archives])
    profiles = np.stack([entry[3] for entry in archives])
    budgets = np.stack([entry[4] for entry in archives])
    with np.load(root/f"e217/early/{w}/record/record.npz") as z:
        index = {(d,m):i for i,(d,m) in enumerate(zip(z["day"],z["member"]))}
        ix = [[index[d,m] for m in range(5)] for d in dates]
        baseline = np.stack([z[k][ix] for k in ("air","nh4","max_do")],axis=-1)
    return dates, baseline, common, found, profiles, budgets


def calc(root):
    rows,counts,comparison=[],[],[]
    for w in ("raw","refit"):
        dates,baseline,common,found,_,budgets = load(root,w)
        base=metrics(baseline)
        for arm in ARMS:
            fallback=np.full(len(dates),np.nan)
            if arm=="common":
                history=common
            else:
                with np.load(root/f"e224/{w}/{arm}.npz") as z:
                    history=z["trace"].reshape(34,5,95,3)
                    if arm in ("perfect","lag"):
                        fallback=100*(~z["available"].reshape(8,34,5)).mean(axis=(0,2))
            values=metrics(history)
            delta=values-base
            keep=(delta[...,1:]<=[.05+1e-12,0,0])
            all_ok=keep.all(axis=(1,2))
            if arm=="common":
                np.testing.assert_array_equal(found,all_ok)
            saved=100*(1-values[...,0]/base[...,0])
            day_saved=saved.mean(1)
            for i,d in enumerate(dates):
                for m in range(5):
                    rows.append(dict(world=w,arm=arm,day=d,member=m,saved=saved[i,m],
                                     nh_delta=delta[i,m,1],nh_minutes_delta=delta[i,m,2],do_minutes_delta=delta[i,m,3],
                                     feasible=keep[i,m].all(),date_feasible=all_ok[i],fallback_pct=fallback[i]))
            ci_index=(np.random.default_rng(224).integers(0,34,(5000,5,1))+np.arange(7)).reshape(5000,-1)[:,:34]%34
            low,high=np.quantile(day_saved[ci_index].mean(1),[.025,.975])
            counts.append(dict(world=w,arm=arm,days=all_ok.sum(),members=keep.all(-1).sum(),saving=day_saved.mean(),
                               lo=low,hi=high,mean_fail_days=(~keep[:,:,0].all(1)).sum(),nh_fail_days=(~keep[:,:,1].all(1)).sum(),
                               do_fail_days=(~keep[:,:,2].all(1)).sum(),nh_delta=delta[:,:,1].mean(),
                               nh_minutes_delta=delta[:,:,2].mean(),do_minutes_delta=delta[:,:,3].mean(),
                               fallback_pct=fallback.mean(),passed=all_ok.sum()>=28 and day_saved.mean()>=5 and low>0))
        for j,budget in enumerate((8,16)):
            for name,ix in (("all",np.arange(34)),("pilot",np.arange(0,34,2)),("other",np.arange(1,34,2))):
                ok=np.isfinite(budgets[ix,j])
                b=base[ix,:,0].mean(1)
                sav=100*(1-budgets[ix,j][ok]/b[ok])
                comparison.append(dict(world=w,generations=budget,group=name,found=ok.sum(),days=len(ix),saving=sav.mean() if len(sav) else np.nan))
    out=root/"e224"
    cells=pd.DataFrame(rows)
    cells.to_csv(out/"cells.csv",index=False)
    df=pd.DataFrame(counts)
    df.to_csv(out/"summary.csv",index=False)
    pd.DataFrame(comparison).to_csv(out/"budget.csv",index=False)
    for w,g in cells.groupby("world"):
        ds=g.groupby(["day","arm"]).date_feasible.first().unstack()
        print(w,"perfect vs lag paired date counts",ds.value_counts(subset=["perfect","lag"]).to_dict())
    print(df.round(3).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    calc(p.parse_args().root)
