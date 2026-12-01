"""Regenerate airflow commands and state transitions with the original sklearn models."""
from pathlib import Path
import argparse
import joblib
import numpy as np
import pandas as pd
from feedback_pairs import ARMS, GRID, BINS, inputs, park, dataset
from score_feedback import collect, baselines


def shadow(dyn,model,floor,initial,previous,old,start,pairs):
    k=len(pairs)
    s=np.tile(initial,(k*5,1))
    prev=np.tile(previous,(k*5,1))
    members=np.tile(np.arange(5),k)
    acc=np.zeros((len(s),4))
    end=min(start+12,95)
    for t in range(start,end):
        x=np.column_stack([s,np.tile(old["exo"][t,:4],(len(s),1))])
        factor=np.repeat(pairs[:,int(t-start>=6)],5)
        air=park.action_to_air(park.air_to_action(np.maximum(model.predict(x)*factor,floor[np.digitize(s[:,0].astype(np.float32),BINS,right=True)])))
        zone=air[:,None]*old["frac"][t]
        s=dyn.step(s,np.tile(old["exo"][t],(len(s),1)),zone,prev,members)
        prev=zone
        acc+=np.c_[air/4,s[:,0],15*(s[:,0]>4),15*(s[:,2:].max(1)>2)]
    acc[:,1]/=end-start
    return acc.reshape(k,5,4)


def check(root,w):
    ds,env,floor=inputs(root,w,exact=True)
    split,table=dataset(root)
    assert len(split["train"])==108 and set(ds).isdisjoint(split["train"])
    model=joblib.load(root/"e225/feedback.joblib")
    assert model.n_features_in_==9
    days=sorted(set(split["train"])|set(split["val"]))
    archive=baselines(root,w,ds)
    report=pd.read_csv(root/"e225/summary.csv").query("world==@w")
    checks=0
    for arm in ARMS:
        d=collect(root,w,arm)
        eps=list(zip(d["day"],d["member"]))
        env.reset(eps)
        np.testing.assert_array_equal(d["source"],[max(p for p in days if p<date) for date,m in eps])
        if arm in ("front","pair"):
            pairs=np.array([(a,b) for a in GRID for b in (GRID if arm=="pair" else [1.])])
            for shard in (0,1):
                with np.load(root/f"e225/{w}/{arm}_{shard}.npz") as z:
                    s=z["scores"]
                    ref=s[:,:,np.flatnonzero((pairs==1).all(1)).item()]
                    criterion=(s[:,:,:,:,1:]-ref[:,:,None,:,1:]<=[.05+1e-12,0,0]).all(axis=(-1,-2))
                    index=np.where(criterion,s[...,0].mean(-1),np.inf).argmin(-1)
                    np.testing.assert_array_equal(pairs[index],z["scales"])
                    if shard==0:
                        trial_score=s[3,0]
            checks+=1
        else:
            np.testing.assert_allclose(d["scales"],int(arm[5:])/100)
        for t in range(95):
            if t==36 and arm in ("front","pair"):
                np.testing.assert_allclose(shadow(env.dyn,model,floor,env.state[0],env.prev_zone[0],table[d["source"][0]],t,pairs),trial_score,rtol=0,atol=1e-7)
            x=np.column_stack([env.state,env.x["exo"][:,t,:4]])
            lo=floor[np.digitize(env.state[:,0].astype(np.float32),BINS,right=True)]
            flow=np.maximum(model.predict(x)*d["scales"][:,t//12,int(t%12>=6)],lo)
            _,_,_,_,info=env.step(park.air_to_action(flow))
            np.testing.assert_allclose(np.c_[info["air"],env.state[:,0],env.state[:,2:].max(1)],d["trace"][:,t],atol=1e-9,rtol=0)
        h=d["trace"].reshape(34,5,95,3)
        for name,b in archive.items():
            q=report.query("arm==@arm and reference==@name").iloc[0]
            gaps=np.stack([(h[...,1]-b[...,1]).mean(-1),15*((h[...,1]>4).sum(-1)-(b[...,1]>4).sum(-1)),15*((h[...,2]>2).sum(-1)-(b[...,2]>2).sum(-1))],axis=-1)
            water=gaps.mean(0)<=[.05+1e-12,0,0]
            np.testing.assert_equal(water.all(1).sum(),q.period_members)
            np.testing.assert_equal((gaps<=[.05+1e-12,0,0]).all((1,2)).sum(),q.days)
            np.testing.assert_allclose(np.mean(100*(1-h[...,0].sum(-1)/b[...,0].sum(-1))),q.saving)
            assert q.passed==(q.period_members==5 and q.saving>=5 and q.lo>0)
    print(w, "80750 sklearn transitions, all candidate selections, two complete forecast grids and two reference judgments verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("world")
    a=p.parse_args();check(a.root,a.world)
