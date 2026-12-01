"""Collect strictly pre-command features and paired six-hour cut outcomes."""
from pathlib import Path
import argparse
import sys
import joblib
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e225"))
import feedback_pairs as f

STARTS=tuple(range(0,72,12))


def branches(dyn,model,floor,state,previous,exo,frac,t):
    n=len(state)
    values=np.zeros((n,5,2,3))
    for m in range(5):
        s=np.repeat(state,2,axis=0)
        p=np.repeat(previous,2,axis=0)
        member=np.full(2*n,m)
        for k in range(t,t+24):
            ex=np.repeat(exo[:,k],2,axis=0)
            factor=np.tile([1.,.8 if k<t+12 else 1.],n)
            flow=f.park.action_to_air(f.park.air_to_action(f.command(model,s,ex,factor,floor)))
            zone=flow[:,None]*np.repeat(frac[:,k],2,axis=0)
            s=dyn.step(s,ex,zone,p,member)
            p=zone
            values[:,m]+=np.c_[s[:,0]/24,15*(s[:,0]>4),15*(s[:,2:].max(1)>2)].reshape(n,2,3)
    return values


def choose(scores,members,pairs):
    ref=np.flatnonzero((pairs==1.).all(1)).item()
    keep=np.arange(5)[None,:]!=members[:,None]
    good=(scores[...,1:]-scores[:,ref:ref+1,:,1:]<=[.05+1e-12,0,0]).all(-1)
    feasible=(good | ~keep[:,None,:]).all(-1)
    air=np.where(keep[:,None,:],scores[...,0],0).sum(-1)/4
    return pairs[np.where(feasible,air,np.inf).argmin(1)]


def collect(root,w,shard):
    dev,reference,floor=f.inputs(root,w)
    split,data=f.dataset(root)
    model=joblib.load(root/"e225/feedback.joblib")
    output=root/"e226"/w
    output.mkdir(parents=True,exist_ok=True)
    for streams,ds in ((("fit",),split["train"]),(("base","omit"),dev)):
        dates=ds[shard::2]
        env=reference.__class__({d:data[d] for d in dates},reference.dyn)
        episodes=[(d,m) for d in dates for m in range(5)]
        for stream in streams:
            dest=output/f"{stream}{shard}.npz"
            if dest.exists():
                continue
            obs=env.reset(episodes)
            n=len(obs)
            hist=[obs[:,0].copy() for _ in range(4)]
            if stream=="omit":
                archive=sorted(set(split["train"])|set(split["val"]))
                prev=[max(p for p in archive if p<d) for d,_ in episodes]
                ex=np.stack([data[p]["exo"] for p in prev])
                fr=np.stack([data[p]["frac"] for p in prev])
            features=[];values=[];states=[];zones=[];trace=[];scales=[];score=[]
            for t in range(95):
                if t in STARTS:
                    features.append(np.column_stack([obs,obs[:,0]-hist[-1],obs[:,0]-hist[0]]))
                    states.append(env.state.copy());zones.append(env.prev_zone.copy())
                    values.append(branches(env.dyn,model,floor,env.state,env.prev_zone,env.x["exo"],env.x["frac"],t))
                if t%12==0:
                    factor=np.ones((n,2))
                    if stream=="omit":
                        pairs=f.candidates("pair")
                        v=f.forecasts(env.dyn,model,floor,env.state,env.prev_zone,ex,fr,t,pairs)
                        factor=choose(v,env.member,pairs)
                        score.append(v)
                    scales.append(factor)
                hist=[*hist[1:],obs[:,0].copy()]
                flow=f.command(model,env.state,env.x["exo"][:,t],factor[:,int(t%12>=6)],floor)
                obs,_,_,done,info=env.step(f.park.air_to_action(flow))
                trace.append(np.c_[info["air"],env.state[:,0],env.state[:,2:].max(1)])
            assert done
            tmp=dest.with_suffix(".part.npz")
            np.savez_compressed(tmp,day=[d for d,_ in episodes],member=env.member,obs=features,values=values,
                                state=states,zone=zones,trace=np.stack(trace,1),scales=scales,scores=score)
            tmp.replace(dest)
            print(w,stream,shard,len(episodes)*len(STARTS),"labeled windows",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    p.add_argument("world",choices=("raw","refit"));p.add_argument("shard",type=int,choices=(0,1))
    a=p.parse_args();collect(a.root,a.world,a.shard)
