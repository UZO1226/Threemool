"""Replay every executed command in sklearn and independently check one forecast per planner."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from score_days import load, ARMS
from shared_schedule import inputs, park, BINS
from planner import GRID


def shadow(env,daysource,state,prev,start,lower):
    """Original sklearn at a held decision, evaluating every candidate and planning member."""
    m=np.tile(np.arange(5),7)
    mult=np.repeat(np.r_[1.,GRID],5)
    s=np.repeat(state[None,:],35,axis=0)
    zprev=np.repeat(prev[None,:],35,axis=0)
    steps=[]
    for t in range(start,95):
        a=daysource["air"][t]*(mult if t<start+12 else np.ones(35))
        a[5:]=np.maximum(a[5:],lower[np.digitize(s[5:,0].astype(np.float32),BINS,right=True)])
        a=park.action_to_air(park.air_to_action(a))
        zone=a[:,None]*daysource["frac"][t]
        exo=np.tile(daysource["exo"][t],(35,1))
        s=env.dyn.step(s,exo,zone,zprev,m)
        zprev=zone
        steps.append(np.c_[a/4,s[:,0],15*(s[:,0]>4),15*(s[:,2:].max(1)>2)])
    v=np.stack(steps).sum(0)
    v[:,1]/=95-start
    return v.reshape(7,5,4)


def check(root,w):
    dates,env,lower=inputs(root,w,exact=True)
    d,base,common,found,prof,_=load(root,w)
    np.testing.assert_array_equal(dates,d)
    _,prep=park.choices.folds.paths(root/"e139/main",108)
    split,table=park.choices.folds.load_days(prep/"data.pkl")
    archive=sorted(set(split["train"])|set(split["val"]))
    eps=[(d,m) for d in dates for m in range(5)]
    cells=pd.read_csv(root/"e224/cells.csv").query("world==@w")
    before_score=0
    for arm in ARMS:
        env.reset(eps)
        scores=None
        if arm=="common":
            trace=common.reshape(170,95,3)
            factors=np.repeat(prof,5,axis=0)
            source=[d for d,m in eps]
        else:
            with np.load(root/f"e224/{w}/{arm}.npz") as z:
                trace,factors,source=z["trace"],z["factor"],z["source_day"]
                if arm in ("perfect","lag"):
                    scores=z["scores"]
                    assert scores.shape==(8,170,7,5,4)
                    ref=scores[:,:,:1]
                    cand=scores[:,:,1:]
                    over=cand[...,1:]-ref[...,1:]-[.05,0,0]
                    safe=(over<=1e-12).all(axis=(-1,-2))
                    air=cand[...,0].mean(-1)
                    penalty=air/ref[...,0].mean(-1)+np.maximum(over,0).max(-2)@[20.,.02,.02]
                    pick=np.where(safe.any(-1),np.where(safe,air,np.inf).argmin(-1),penalty.argmin(-1))
                    np.testing.assert_array_equal(GRID[pick].T,factors)
                    np.testing.assert_array_equal(safe.any(-1),z["available"])
                elif arm.startswith("fixed"):
                    np.testing.assert_array_equal(factors,np.full_like(factors,int(arm[5:])/100))
            expected=[day if arm=="perfect" else max(x for x in archive if x<day) for day,m in eps]
            np.testing.assert_array_equal(expected,source)
        srcair=np.stack([table[day]["air"] for day in source])
        for t in range(95):
            if t==48 and scores is not None:
                i=43
                original=shadow(env,table[source[i]],env.state[i],env.prev_zone[i],t,lower)
                np.testing.assert_allclose(original,scores[t//12,i],rtol=0,atol=1e-7)
                before_score+=original.size//4
            band=np.digitize(env.state[:,0].astype(np.float32),BINS,right=True)
            proposed=np.maximum(srcair[:,t]*factors[:,t//12],lower[band])
            _,_,_,_,info=env.step(park.air_to_action(proposed))
            np.testing.assert_allclose(np.c_[info["air"],env.state[:,0],env.state[:,2:].max(1)],trace[:,t],rtol=0,atol=1e-8)
        b=base.reshape(170,95,3)
        ok=(trace[:,:,1].mean(1)<=b[:,:,1].mean(1)+.05+1e-12)&((trace[:,:,1]>4).sum(1)<=(b[:,:,1]>4).sum(1))&((trace[:,:,2]>2).sum(1)<=(b[:,:,2]>2).sum(1))
        data=cells.query("arm==@arm").sort_values(["day","member"])
        np.testing.assert_array_equal(ok,data.feasible)
        np.testing.assert_allclose(100*(1-trace[:,:,0].sum(1)/b[:,:,0].sum(1)),data.saved)
        if arm=="common":np.testing.assert_array_equal(ok.reshape(-1,5).all(1),found)
    print(w, len(ARMS)*170*95,"executed sklearn transitions;",before_score,"independent forecast branch metrics; all choices, dates and outcomes verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("world",choices=("raw","refit"))
    a=p.parse_args()
    check(a.root,a.world)
