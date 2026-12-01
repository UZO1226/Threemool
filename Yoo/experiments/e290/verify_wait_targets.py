"""Recreate date-excluded future outcomes by forward scanning and verify the trained waiting model."""
import argparse
from pathlib import Path

import numpy as np

from stopping import PROJECT, WORLDS, archived_fit


def solve(x, y):
    count = len(x)
    penalty = np.column_stack([np.sqrt(.001*count)*np.eye(x.shape[1]-1),np.zeros(x.shape[1]-1)])
    target = y.reshape(count,-1)
    return np.linalg.lstsq(np.vstack([x,penalty]),np.vstack([target,np.zeros((len(penalty),target.shape[1]))]),rcond=None)[0]


def verify(root,seed):
    data=[archived_fit(root,seed,w) for w in WORLDS]
    x=np.concatenate([p["obs"] for p in data],axis=1).astype(float)
    y=np.concatenate([p["delta"] for p in data],axis=1)
    dates=np.concatenate([p["day"] for p in data])
    continuations=np.zeros((7,len(dates),4))
    for date in sorted(set(dates)):
        left=np.flatnonzero(dates!=date)
        held=np.flatnonzero(dates==date)
        assert len(left)==110 and len(held)==10 and not set(dates[held]) & set(dates[left])
        schedule=np.zeros((7,len(held)),int)
        for t in range(7):
            train=x[t,left]
            scale=train.std(axis=0)
            scale[train.max(axis=0)==train.min(axis=0)]=1.
            design=np.column_stack([(x[t]-train.mean(axis=0))/scale,np.ones(len(dates))])
            fitted=solve(design[left],y[t,left])
            values=(design[held]@fitted).reshape(len(held),3,4)
            for i,options in enumerate(values):
                allowed=[(0.,0)]
                for j,(gain,nh,do,mean) in enumerate(options,start=1):
                    if gain>0 and nh<=0 and do<=0 and mean<=.05:
                        allowed.append((gain,j))
                schedule[t,i]=max(allowed,key=lambda z:z[0])[1]
        for t in range(7):
            for i,episode in enumerate(held):
                for later in range(t+1,7):
                    choice=schedule[later,i]
                    if choice:
                        continuations[t,episode]=y[later,episode,choice-1]
                        break
    with np.load(root/PROJECT/f"s{seed}/model.npz") as model:
        for t in range(7):
            design=np.column_stack([(x[t]-model["mu"][t])/model["sd"][t],np.ones(len(dates))])
            independent=solve(design,continuations[t])
            np.testing.assert_allclose(design@independent,design@model["wait"][t],rtol=1e-9,atol=1e-8)
    print(seed, "all 840 date-excluded waiting predictions verified against forward scans",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    args=p.parse_args()
    verify(args.root,args.seed)
