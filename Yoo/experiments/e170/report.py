"""Read resource use first, then estimate paired outcomes on supported curves."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path("/home/jio/fcsrl_src/results/e170/main")
METHODS=("ppolag","fcsrl")
WORLDS=("e63","prefix148")
SCALES=(800,900,1000,1100,1250)
FIELDS=("air","cost","nh4_excess","do_minutes")


def read(air_only):
    dims=1 if air_only else len(FIELDS)
    values=np.empty((10,2,2,5,33,dims))
    dates=None
    for s,m,w,k in np.ndindex(values.shape[:4]):
        filename=f"{METHODS[m]}_{s}_{WORLDS[w]}_{SCALES[k]}.npz"
        with np.load(ROOT/filename) as f:
            if dates is None:
                dates=f["dates"]
            np.testing.assert_array_equal(dates,f["dates"])
            air=f["air"]
            metrics=[air.sum(-1)*.25]
            if not air_only:
                nh4,do=f["nh4"],f["do"]
                cost=(nh4>4)|(np.cumsum(nh4,axis=-1)>380)
                metrics.extend([cost.sum(-1),np.maximum(nh4-4,0).sum(-1)*.25,(do>2).sum(-1)*15])
            values[s,m,w,k]=np.stack(metrics,-1).reshape(3,33,5,dims).mean(axis=(0,2))
    return values,pd.DatetimeIndex(dates)


def air_report():
    values,_=read(True)
    air=values.mean(axis=4)[...,0]
    rows=[]
    for s,w in np.ndindex(10,2):
        curves=air[s,:,w]
        rows.append(dict(seed=s,world=WORLDS[w],low_air=curves.min(1).max(),
                         high_air=curves.max(1).min(),native_frozen=curves[0,2],
                         native_fcsrl=curves[1,2],decreasing=int((np.diff(curves,axis=1)<0).any(1).sum())))
    table=pd.DataFrame(rows)
    table.to_csv(ROOT/"air_support.csv",index=False)
    print("Supported two-policy curves:",(table.high_air>table.low_air).sum(),"of",len(table))


def gap(curves):
    """Each world has its own common average-air range for the two methods."""
    out=np.full((3,3),np.nan)
    for world in range(2):
        pair=curves[:,world]
        lo,hi=pair[:,:,0].min(axis=1).max(),pair[:,:,0].max(axis=1).min()
        if hi<=lo:
            continue
        grid=np.linspace(lo,hi,21)
        means=[]
        for curve in pair:
            c=curve[curve[:,0].argsort()]
            x,idx,n=np.unique(c[:,0],return_index=True,return_counts=True)
            y=np.add.reduceat(c[:,1:],idx,axis=0)/n[:,None]
            means.append([np.interp(grid,x,v).mean() for v in y.T])
        out[world]=np.subtract(means[1],means[0])
    out[2]=out[1]-out[0]
    return out


def score():
    assert (ROOT/"air_support.csv").is_file()
    series,dates=read(False)
    curves=series.mean(axis=4)
    row=[]
    for s,m,w,k in np.ndindex(curves.shape[:4]):
        row.append(dict(seed=s,method=METHODS[m],world=WORLDS[w],scale=SCALES[k],**dict(zip(FIELDS,curves[s,m,w,k]))))
    pd.DataFrame(row).to_csv(ROOT/"curves.csv",index=False)
    centers=np.stack([gap(c) for c in curves])
    comparisons=[*WORLDS,"shift"]
    pd.DataFrame([dict(seed=s,comparison=comparisons[w],**dict(zip(FIELDS[1:],centers[s,w])))
                  for s,w in np.ndindex(10,3)]).to_csv(ROOT/"seed_effects.csv",index=False)
    central=centers.mean(axis=0)
    calendar=pd.date_range("2021-10-01",periods=40)
    ids=dates.get_indexer(calendar)
    rng=np.random.default_rng(0)
    boot=[]
    for _ in range(2000):
        seeds=rng.integers(10,size=10)
        day=ids[((rng.integers(40,size=(8,1))+np.arange(5))%40).ravel()]
        day=day[day>=0]
        if not len(day):
            continue
        c=np.take(series,day,axis=4).mean(axis=4)
        effects={s:gap(c[s]) for s in set(seeds)}
        val=np.mean([effects[s] for s in seeds],axis=0)
        if np.isfinite(val).all():
            boot.append(val)
    enough=np.isfinite(central).all() and len(boot)>=1900
    low,high=np.quantile(boot,[.025,.975],axis=0) if enough else (np.full((3,3),np.nan),)*2
    rows=[dict(comparison=comparisons[w],metric=FIELDS[j+1],value=central[w,j],
               low=low[w,j],high=high[w,j],supported=len(boot),draws=2000)
          for w,j in np.ndindex(3,3)]
    table=pd.DataFrame(rows)
    table.to_csv(ROOT/"metrics.csv",index=False)
    print(table.round(4).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["air","score"])
    args=p.parse_args()
    if args.mode=="air":
        air_report()
    else:
        score()
