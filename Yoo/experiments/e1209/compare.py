"""Pair budget-ceiling trajectories with the same controller and fixed references."""
from itertools import product
import runpy

import numpy as np
import pandas as pd
from ceiling import HERE, OUT, TABLES, WORLDS, ARMS, allowed_days, old
from replay import native

weights=runpy.run_path(str(HERE.parent/"e1121/report.py"))["weights"]
MODES=("cap","exact","free","uniform100")


def summarize(arr):
    air,nh,do=arr[...,:3].transpose(3,0,1,2)
    volume=air.sum(-1)*.25
    metrics=np.stack([volume,15*(nh>4).sum(-1),15*(do>2).sum(-1)],axis=-1)
    return metrics.reshape(2,33,5,3).mean(2)


def main():
    days=allowed_days()
    episodes=[(d,m) for d in days for m in range(5)]
    daily=np.empty((2,8,4,2,33,3))
    stats=[]
    for w,seed in product(range(2),range(8)):
        world=WORLDS[w]
        with np.load(OUT/f"{world}_{seed}.npz") as z, np.load(old.root/f"e1208/{world}_{seed}.npz") as base:
            for key in ("days","train","quotas"):
                np.testing.assert_equal(z[key],base[key])
            cap=z["values"]
            exact=base["values"]
            daily[w,seed,0]=summarize(cap)
            daily[w,seed,1]=summarize(exact[2:])
            daily[w,seed,2]=summarize(np.stack([native(a,seed,world,episodes) for a in ARMS]))
            daily[w,seed,3]=summarize(exact[[0,0]])
            used=np.add.reduceat(cap[...,0]*.25,np.arange(0,95,4),axis=2)
            unused=.99*z["quotas"]-used
            assert unused.min()>=-1e-7
            for a,arm in enumerate(ARMS):
                change=cap[a,...,0]-cap[a,...,3]
                stats.append([world,seed,arm,(change< -1e-6).mean(),(change>1e-6).mean(),
                              unused[a].sum(-1).mean(),(unused[a]<=1e-6).mean()])
    TABLES.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(OUT/"daily.npz",daily=daily,days=days)
    pd.DataFrame(stats,columns="world seed arm clipped increased unused_m3 exhausted".split()).to_csv(TABLES/"commands.csv",index=False)
    means=daily.mean(-2)
    levels=pd.DataFrame(means.mean(1).reshape(-1,3),index=pd.MultiIndex.from_product([WORLDS,MODES,ARMS],names=["world","mode","arm"]),columns=["air_m3","nh4_min","do_min"])
    levels.to_csv(TABLES/"levels.csv")
    rng=np.random.default_rng(198)
    ss=np.vstack([np.arange(8),rng.integers(8,size=(399,8))])
    samples=np.stack([np.einsum("wsmadk,d->wmak",daily[:,seeds],wt)/8 for seeds,wt in zip(ss,weights(np.array(days)))])
    paired=[]
    gates=[]
    for b,a in product(range(1,4),range(2)):
        x=means[:,:,0,a]
        y=means[:,:,b,a]
        save=(x[:,:,0]<=.99*y[:,:,0]).all(0)
        nh=(x[:,:,1]<=y[:,:,1]).all(0)
        do=(x[:,:,2]<=y[:,:,2]).all(0)
        for s in range(8):
            gates.append([MODES[b],ARMS[a],s,save[s],nh[s],do[s],save[s] and nh[s] and do[s]])
        ds=samples[:,:,0,a]-samples[:,:,b,a]
        for w,k in product(range(2),range(3)):
            lo,hi=np.quantile(ds[1:,w,k],[.025,.975])
            paired.append([MODES[b],ARMS[a],WORLDS[w],levels.columns[k],ds[0,w,k],lo,hi])
    gates=pd.DataFrame(gates,columns="ref arm seed saves nh4 do joint".split())
    gates.to_csv(TABLES/"seeds.csv",index=False)
    pd.DataFrame(paired,columns="ref arm world metric delta lo hi".split()).to_csv(TABLES/"contrasts.csv",index=False)
    print(levels.round(2))
    print(gates.groupby(["ref","arm"])[["saves","nh4","do","joint"]].sum())
    print("primary gate",gates.query("ref == 'exact' and arm == 'full'").joint.sum()>=7)


if __name__=="__main__":
    main()
