"""Evaluate timestamped same-clock analog forecasts before using them in aeration control."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PROJECT="e487_driver_analogs"
RAW=Path("/home/jio/사물/Yoo/data/dynamic-modeling-of-wastewater-treatment-process")
CHEM=["S_NH","S_ND","X_ND","S_S","X_S"]
METHODS=("persist","clock","analog")


class Drivers:
    def __init__(self,root):
        paths=[RAW/"train_val_test_online_dataset.csv",RAW/"train_val_test_dynamic_influent.csv"]
        hashes=json.loads((root/"e30/prepared/data_manifest.json").read_text())["raw_sha256"]
        for path in paths:
            assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[path.name]
        d=pd.read_csv(paths[0],sep="\t",parse_dates=["DATETIME"]).set_index("DATETIME")
        c=pd.read_csv(paths[1],sep="\t",skiprows=[1],usecols=["Time",*CHEM])
        self.index=d.index
        assert (np.diff(self.index)==np.timedelta64(15,"m")).all()
        times=np.arange(len(d))*15/1440
        original=c.Time.to_numpy()
        pos=np.searchsorted(original,times,side="right")-1
        assert np.all(pos>=0) and np.all(original[pos]<=times)
        self.inlet=np.column_stack((d.Q_inf,d.Temp,c[CHEM].to_numpy()[pos]))
        zone=d[[f"Q_air_{i}" for i in range(1,6)]].to_numpy()
        assert (zone.sum(1)>1).all()
        self.zone=zone/zone.sum(1)[:,None]
        assert np.isfinite(self.inlet).all() and np.isfinite(self.zone).all()

    def library(self,ix,banned):
        origins=np.arange(ix-96,1,-96)[::-1]
        origins=origins[(self.index[origins+11].normalize()<self.index[ix].normalize()-pd.Timedelta(days=1))
                        & ~self.index[origins].normalize().isin(banned)
                        & ~self.index[origins+11].normalize().isin(banned)]
        return origins[-28:]


def predict(series,ix,origins,check=False):
    out=np.tile(series[ix],(3,12,1))
    if not len(origins):
        return out,np.array([]),np.array([],int)
    lags=np.array([-2,-1,0])
    x=series[origins[:,None]+lags]
    scale=x.std(0)
    standardized=np.divide(x-series[ix+lags],scale,out=np.zeros_like(x),where=scale>=1e-6)
    distances=np.sqrt(np.square(standardized).sum(axis=(1,2)))
    threshold=np.partition(distances,min(5,len(origins))-1)[min(5,len(origins))-1]
    chosen=np.flatnonzero(distances<=threshold)
    closest=distances.min()
    if closest==0:
        chosen=np.flatnonzero(distances==0)
        weights=np.ones(len(chosen))
    else:
        weights=np.exp(-distances[chosen]/closest)
    weights/=weights.sum()
    paths=series[origins[:,None]+np.arange(1,12)]
    out[1,1:]=paths.mean(0)
    out[2,1:]=np.einsum("n,nhd->hd",weights,paths[chosen])
    assert np.all(out[2,1:]>=paths[chosen].min(0)-1e-8) and np.all(out[2,1:]<=paths[chosen].max(0)+1e-8)
    if check:
        direct=[sum(((series[j+l,c]-series[ix+l,c])/scale[a,c])**2
                    for a,l in enumerate(lags) for c in range(series.shape[1]) if scale[a,c]>=1e-6)**.5 for j in origins]
        np.testing.assert_allclose(distances,direct,rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(out[2,1:],sum(w*series[j+1:j+12] for w,j in zip(weights,origins[chosen])),
                                   rtol=1e-12,atol=1e-12)
    return out,weights,origins[chosen]


def run(root,seed,pilot):
    sources=Drivers(root)
    timing=pd.read_csv(HERE.parent/"e478"/"timing.csv").query("seed==@seed")
    output=root/PROJECT/f"s{seed}"
    if not pilot:
        output.mkdir(exist_ok=True,parents=True)
    losses,neighbors=[],[]
    for stage,group in timing.groupby("stage"):
        with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_raw.npz") as f:
            days=pd.DatetimeIndex(np.unique(f["day"]))
            np.testing.assert_array_equal(np.unique(f["day"][f["code"]>0]),np.sort(group.day))
        banned=days.union(days-pd.Timedelta(days=1)).union(days+pd.Timedelta(days=1))
        saved=[]
        for row in group.itertuples():
            now=pd.Timestamp(row.day)+pd.Timedelta(minutes=12+15*row.step)
            ix=sources.index.get_loc(now)
            lib=sources.library(ix,banned)
            np.testing.assert_allclose(sources.inlet[ix,2],row.current,atol=1e-8,rtol=0)
            predicted=[]
            for key,series in (("inlet",sources.inlet),("zone",sources.zone)):
                path,w,selected=predict(series,ix,lib,pilot)
                np.testing.assert_array_equal(path[:,0],np.repeat(series[ix][None],3,axis=0))
                for j,weight in zip(selected,w):
                    neighbors.append(dict(seed=seed,stage=stage,day=row.day,step=row.step,driver=key,
                                          origin=str(sources.index[j]),last=str(sources.index[j+11]),weight=weight))
                actual=series[ix+1:ix+12]
                if key=="inlet":
                    error=np.abs(path[:,1:,0]*path[:,1:,2]-actual[:,0]*actual[:,2])/1000.
                else:
                    np.testing.assert_allclose(path.sum(-1),1.,atol=1e-10)
                    error=np.abs(path[:,1:]-actual).sum(-1)/2
                for method,e in zip(METHODS,error):
                    losses.append(dict(seed=seed,stage=stage,day=row.day,step=row.step,driver=key,method=method,
                                       eligible=len(lib),mae=e.mean(),early_mae=e[:3].mean(),after_release_mae=e[3:].mean()))
                predicted.append(path)
            saved.append(np.concatenate(predicted,axis=-1))
        if not pilot:
            np.savez_compressed(output/f"{stage}.npz",day=group.day.to_numpy(str),step=group.step.to_numpy(),
                                methods=np.array(METHODS),prediction=np.stack(saved))
    if not pilot:
        pd.DataFrame(losses).to_csv(output/"losses.csv",index=False)
        pd.DataFrame(neighbors).to_csv(output/"neighbors.csv",index=False)
    print(seed,"forecasts checked",flush=True)


def report(root):
    for name in ("losses","neighbors"):
        d=pd.concat([pd.read_csv(root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)])
        d.to_csv(HERE/f"{name}.csv",index=False)
        if name=="losses":
            for _,g in d.groupby(["stage","day","step","driver","method"]):
                np.testing.assert_allclose(g.mae,g.mae.iloc[0],atol=1e-12,rtol=0)
            d.groupby(["seed","stage","driver","method"]).mae.mean().to_csv(HERE/"by_seed.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    if a.seed is None:
        report(a.root)
    else:
        run(a.root,a.seed,a.pilot)
