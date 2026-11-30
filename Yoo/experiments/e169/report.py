"""Air-matched model shift and paired block intervals."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path("/home/jio/fcsrl_src/results/e169/main")
SCALES=[800,900,1000,1100,1250]
METRICS=["air","cost","nh4_minutes","do_minutes","nh4_excess"]
WORLDS=["v11","past148"]
METHODS=["ppo","fcsrl"]


def read():
    data=np.empty((5,2,2,5,40,5))
    for seed in range(5):
        for m,method in enumerate(METHODS):
            for w,world in enumerate(WORLDS):
                for k,scale in enumerate(SCALES):
                    with np.load(ROOT/f"{method}_{seed}_{world}_{scale}.npz") as x:
                        assert len(np.unique(x["day"]))==40
                        assert np.all(x["day"].reshape(40,5)==x["day"].reshape(40,5)[:,:1])
                        assert np.all(x["member"].reshape(40,5)==np.arange(5))
                        cost=x["v_nh4"]+x["v_do"]
                        daily=np.column_stack((x["air"].sum(1)*.25,cost.sum(1),15*x["v_nh4"].sum(1),
                                                 15*x["v_do"].sum(1),.25*np.maximum(x["nh4"]-4,0).sum(1)))
                        data[seed,m,w,k]=daily.reshape(40,5,5).mean(1)
    return data


def gap(curves):
    air=curves[:,:,:,0]
    low,high=air.min(axis=2).max(),air.max(axis=2).min()
    values=np.full((3,4),np.nan)
    if high<=low:
        return low,high,values
    grid=np.linspace(low,high,21)
    avg=np.empty((2,2,4))
    for m in range(2):
        for w in range(2):
            c=curves[m,w]
            order=c[:,0].argsort()
            x,idx,n=np.unique(c[order,0],return_index=True,return_counts=True)
            y=np.add.reduceat(c[order,1:],idx,axis=0)/n[:,None]
            avg[m,w]=[np.interp(grid,x,col).mean() for col in y.T]
    values[:2]=avg[1]-avg[0]
    values[2]=values[1]-values[0]
    return low,high,values


def report():
    data=read()
    means=data.mean(axis=4)
    rows=[]
    for sidx,m,w,k in np.ndindex(means.shape[:4]):
        rows.append(dict(seed=sidx,method=METHODS[m],world=WORLDS[w],scale=SCALES[k],
                         **dict(zip(METRICS,means[sidx,m,w,k]))))
    pd.DataFrame(rows).to_csv(ROOT/"curves.csv",index=False)
    central=[gap(c) for c in means]
    pd.DataFrame([dict(seed=s,low_air=lo,high_air=hi) for s,(lo,hi,_) in enumerate(central)]).to_csv(ROOT/"overlap.csv",index=False)
    center=np.mean([c[-1] for c in central],axis=0)
    records=[]
    rng=np.random.default_rng(0)
    for _ in range(2000):
        seeds=rng.integers(5,size=5)
        days=((rng.integers(40,size=(8,1))+np.arange(5))%40).ravel()
        curves=np.take(data,days,axis=4).mean(axis=4)
        results={s:gap(curves[s])[-1] for s in set(seeds)}
        estimate=np.mean([results[s] for s in seeds],axis=0)
        if np.isfinite(estimate).all():
            records.append(estimate)
    if records:
        low,high=np.quantile(records,[.025,.975],axis=0)
    else:
        low=high=np.full_like(center,np.nan)
    out=pd.DataFrame([dict(comparison=comp,metric=metric,value=center[j,k],low=low[j,k],high=high[j,k],
                           supported_resamples=len(records),draws=2000)
                      for j,comp in enumerate(["v11","past148","shift"])
                      for k,metric in enumerate(METRICS[1:])])
    out.to_csv(ROOT/"metrics.csv",index=False)
    print(out.round(3).to_string(index=False))


if __name__=="__main__":
    report()
