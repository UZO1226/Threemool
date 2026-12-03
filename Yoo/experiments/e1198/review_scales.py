"""Audit nominal scales, actual air and bounds after removing NH4-dominated points."""
import numpy as np
import pandas as pd
from verify import equality, compare
from daily_air import ROOT, dates, support


def frontier(points, equal_quality):
    kept=[]
    for p in points:
        dominated=(points[:,0]<=p[0]) & (points[:,1]<p[1])
        if equal_quality:
            dominated |= (points[:,0]<p[0]) & (points[:,1]==p[1])
        if not dominated.any():
            kept.append(p)
    return np.asarray(kept)


def value(points, air):
    ordered=np.unique(points[:,0])
    if len(ordered)==1:
        assert np.allclose(air,ordered[0])
        return points[:,1:4].mean(0)
    return equality(points,np.atleast_1d(air))


def main():
    meter=pd.read_csv("../e139/replay.csv").set_index(["prefix","day"])
    for p in (108,148):
        days,keep=dates(p)
        days=days[keep]
        with np.load(ROOT/f"e1181/prefix{p}.npz") as z:
            x=z["daily"][:,[0,2]][:,:,:,keep].transpose(0,3,1,2,4)
        with np.load(ROOT/"e1198/daily_air.npz") as z:
            mask=z[f"p{p}_common"]
            bounds=z[f"p{p}_bounds"]
        print("prefix",p,"mean operating points B and R (air,NH4min,DOmin)")
        print(np.round(x.mean((0,1))[:,:,[0,1,3]],2))
        print("B 0.8 above 1, monotone B/R", (x[:,:,0,0,0]>x[:,:,0,2,0]).mean(),
              (np.diff(x[...,0],axis=-1)>=0).all(-1).mean((0,1)))
        levels=[]; by_scale=[[] for _ in range(5)]
        for s in range(5):
            for d in np.flatnonzero(mask):
                b,r=x[s,d]
                grid=np.linspace(*bounds[s,d],21)
                levels.append([value(b,grid),value(r,grid)])
                for k,pt in enumerate(b):
                    if r[:,0].min()<=pt[0]<=r[:,0].max():
                        by_scale[k].append(value(r,pt[0])-pt[1:4])
        print("levels B/R",np.mean(levels,axis=0))
        print("scale comparison counts, NH4, DO",[(len(a),*np.round(np.mean(a,axis=0)[[0,2]],2)) for a in by_scale])
        print("mean meter, midpoint",np.mean([meter.loc[p,d].air_m3 for d in days[mask]]),bounds[:,mask].mean())
        print("excluded",[(day,(10+np.flatnonzero(bounds[:,d,1]<=bounds[:,d,0])).tolist()) for d,day in enumerate(days) if not mask[d]])
        for equal_quality in (False,True):
            print("drop ties with strictly cheaper air", equal_quality)
            for both in (False,True):
                gaps=np.full((5,len(days)),np.nan)
                for s in range(5):
                    for d,(b,r) in enumerate(x[s]):
                        _,gap=compare((frontier(b,equal_quality),frontier(r,equal_quality) if both else r))
                        gaps[s,d]=gap[0]
                ok=np.isfinite(gaps).all(0)
                w=support.stats.weights(days)[:,ok]
                mass=w.sum(1)
                g=w[mass>0]@gaps[:,ok].mean(0)/mass[mass>0]
                print("NH4 frontier both?",both,"days",ok.sum(),"mean",g[0],"date-only CI",np.percentile(g[1:],[2.5,97.5]))
if __name__=="__main__":main()
