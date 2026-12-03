"""Independently integrate witnesses and enumerate common date choices from the raw traces."""
from itertools import product
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

from paired_supply import HERE,PROJECT,ENDS,LIMIT
from continuations import solve


def totals(trace,end):
    t = trace[...,:end,:]
    return np.stack((np.sum(t[...,0]/4,axis=-1),15*np.sum(t[...,1]>4,axis=-1),
                     15*np.sum(t[...,2]>2,axis=-1),np.mean(t[...,1],axis=-1)),axis=-1)


def verify(root):
    bounds = pd.read_csv(HERE/"bounds.csv").set_index(["seed","stage","scope"])
    metrics = pd.read_csv(HERE/"metrics.csv").set_index(["seed","stage","world","mode","end"])
    proofs = pd.read_csv(HERE/"witness.csv").groupby(["seed","stage","world","kind"])
    pair_log = pd.read_csv(HERE/"flow_pairs.csv").set_index(["seed","stage","world","day","member"]).sort_index()
    verified = 0
    for seed,stage in product(range(10,15),("fit","check")):
        world_changes = []
        for world in ("raw","refit"):
            cell = seed,stage,world
            with np.load(root/PROJECT/f"s{seed}"/f"{stage}_{world}.npz") as f:
                path,off,days,members = (f[k] for k in ("paths","off","day","member"))
                n = len(days)
                rr = np.arange(n)
                ids = list(zip(days,members))
                logged = pair_log.loc[cell].loc[ids]
                raw = np.stack([totals(path,e) for e in ENDS],axis=2)
                neutral = np.stack([totals(off,e) for e in ENDS],axis=1)
                saved = raw-neutral
                saved[...,0] *= 100/neutral[...,0].mean(axis=0)
                flow = raw[1,:,:,0]-raw[0,:,:,0]
                np.testing.assert_allclose(flow,logged[["day_m3","total_m3"]],rtol=0,atol=1e-8)
                diff = (path[1,rr,f["t"],0]-path[0,rr,f["t"],0])/4
                np.testing.assert_allclose(diff,logged.at30_m3)
                np.testing.assert_array_equal(diff>0,logged.changed)
                for name,pathway in (("original",f["old"]),("original_wide",path[f["first"].astype(int),rr]),
                                     ("low",path[0]),("high",path[1])):
                    for k,end in enumerate(ENDS):
                        v = totals(pathway,end).mean(axis=0)-neutral[:,k].mean(axis=0)
                        v[0] *= -100/neutral[:,k,0].mean()
                        log = metrics.loc[(*cell,name,end)]
                        np.testing.assert_allclose(v,log[["saving","nh","do","mean_nh"]].to_numpy(float),atol=1e-8)
                for how in ("air","all"):
                    reported = bounds.loc[cell,how]
                    values = saved.copy().transpose(1,0,2,3)/n
                    if how=="air":
                        values[...,1:] = 0
                    independently = solve(values.reshape(n,2,8))
                    assert reported==(independently is not None)
                    if reported:
                        a = proofs.get_group((*cell,how)).set_index(["day","member"]).loc[ids].high.to_numpy(int)
                        actual = saved[a,rr].mean(axis=0)
                        assert ((actual[:,0]<=LIMIT[0]+1e-8).all() if how=="air" else (actual<=LIMIT+1e-8).all())
                world_changes.append(saved.reshape(2,-1,5,2,4).mean(axis=2))
        costs = np.stack(world_changes)
        z = bounds.loc[seed,stage,"date"]
        dates = np.unique(days)
        np.testing.assert_array_equal(days,np.repeat(dates,5))
        free = np.flatnonzero(np.any(costs[:,0]!=costs[:,1],axis=(0,2,3)))
        best,best_safe,feasible = -np.inf,-np.inf,0
        for values in product((0,1),repeat=len(free)):
            choice = np.zeros(len(dates),int)
            choice[free] = values
            v = costs[:,choice,np.arange(len(dates))].mean(axis=1)
            s = -v[...,0].max()
            best = max(best,s)
            if (v[...,1:]<=LIMIT[1:]+1e-9).all():
                best_safe = max(best_safe,s)
                feasible += 1
        np.testing.assert_allclose(best,z.best_air,atol=1e-8)
        assert 2**len(free)==z.calendars and feasible==z.water
        if feasible:
            np.testing.assert_allclose(best_safe,z.safe_air,atol=1e-8)
        assert (best_safe>=.5-1e-9)==z["all"]
        for kind,target in (("date_air",best),("date_quality",best_safe)):
            if not np.isfinite(target):
                continue
            a = [proofs.get_group((seed,stage,w,kind)).groupby("day").high for w in ("raw","refit")]
            assert all((g.nunique()==1).all() for g in a)
            picks = a[0].first().loc[dates].to_numpy(int)
            np.testing.assert_array_equal(picks,a[1].first().loc[dates])
            v = costs[:,picks,np.arange(len(dates))].mean(axis=1)
            np.testing.assert_allclose(-v[...,0].max(),target,atol=1e-8)
            if kind=="date_quality":
                assert (v[...,1:]<=LIMIT[1:]+1e-9).all()
        verified += 2**len(free)
    print(verified,"calendar assignments and all physical endpoints verified")


if __name__=="__main__":
    warnings.filterwarnings("ignore",message="Unrecognized options detected",category=RuntimeWarning)
    verify(Path(sys.argv[1]))
