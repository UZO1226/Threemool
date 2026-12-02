"""Check each date combination using independently aggregated raw trajectories."""
import argparse
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd


def physical(path, end):
    air, nh, oxygen = path[:,:end].transpose(2,0,1)
    return np.column_stack((air.sum(1)*.25,15*(nh>4).sum(1),15*(oxygen>2).sum(1),nh.mean(1)))


def count(root, seed, stage):
    totals = []
    volumes = []
    for world in ("raw","refit"):
        source = root/"e325_overnight"/f"s{seed}"/stage/world
        dest = root/"e330_midpoint_opportunity"/f"s{seed}"/stage/(world+".npz")
        with np.load(source/"interleaved.npz") as kept, np.load(source/"neutral.npz") as base, np.load(dest) as cut:
            a,n = [np.stack([f[key] for key in ("air","nh4","max_do")],axis=-1) for f in (kept,base)]
            dates = kept["day"][::5]
            enabled = kept["code"][::5] > 0
            if not totals:
                first,active = dates,enabled
            np.testing.assert_array_equal(first,dates)
            np.testing.assert_array_equal(active,enabled)
            for end in (95,120):
                neutral = physical(n,end)
                effects = [physical(path,end)-neutral for path in (a,cut["release"])]
                totals.append(np.stack([x.reshape(len(dates),5,4).sum(axis=1) for x in effects],axis=1))
                volumes.append(neutral[:,0].sum())
    costs = np.stack(totals,axis=2)
    idx = np.arange(len(dates))
    eligible = np.flatnonzero(active)
    counts = np.zeros(4,int)
    best = None
    for choices in product((0,1),repeat=len(eligible)):
        action = np.zeros(len(dates),int)
        action[eligible] = choices
        delta = costs[idx,action].sum(axis=0)
        counts[0] += 1
        if np.any(delta[:,1:] > [0,0,len(dates)*5*.05]):
            continue
        minimum = (-100*delta[:,0]/volumes).min()
        counts[1:] += [1,minimum>0,minimum>=.5]
        best = minimum if best is None else max(minimum,best)
    return [*counts,np.nan if best is None else best]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,nargs="+",choices=range(10,15),default=list(range(10,15)))
    p.add_argument("--stage",nargs="+",choices=["fit","check"],default=["fit","check"])
    p.add_argument("--compare-report",action="store_true")
    a=p.parse_args()
    if a.compare_report:
        expected=pd.read_csv(a.root/"e330_midpoint_opportunity"/"bounds.csv").set_index(["seed","stage"])
    for seed in a.seed:
        for stage in a.stage:
            result=count(a.root,seed,stage)
            if a.compare_report:
                np.testing.assert_allclose(result,expected.loc[(seed,stage),["calendars","safe","positive","half","best_pct"]].to_numpy(float),rtol=0,atol=1e-9,equal_nan=True)
            print(seed,stage,result,flush=True)
