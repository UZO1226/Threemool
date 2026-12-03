"""Fit neutral NH4 rank thresholds for each schedule, then replay frozen policies."""
import argparse
import csv
import hashlib
import io
import os
from pathlib import Path
import sys

import joblib
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e1137"))
import worlds as prev

ROOT=prev.ROOT
RAW=Path(os.getenv("E1138_OUT",ROOT/"e1138"))
MODES=(*prev.WORLDS,"late")
QS=prev.replay.prev.old.QUANTILES
advance=prev.REF.T.p.advance
rank=prev.REF.percentile


def setup():
    _,_,env,floor=prev.REF.T.base.world("raw")
    with np.load(ROOT/"e1112/train.npz") as z:
        train,members=z["day"],z["member"]
    with np.load(ROOT/"e1131/dev_113101.npz") as z:
        days=z["day"]
    assert len(train)==81 and len(days)==27 and not set(train)&set(days)
    profiles=[np.mean([env.day_data[d]["frac"] for d in train],axis=0)]
    for excluded in days:
        others=[env.day_data[d]["frac"] for d in days if d!=excluded]
        assert len(others)==26
        profiles.append(np.mean(others,axis=0))
    return env,floor,joblib.load(ROOT/"e225/feedback.joblib"),train,members,days,np.stack(profiles)


def freeze():
    source,floor,fb,train,members,days,profiles=setup()
    source.dyn,_=prev.REF.load_dynamics(source,0)
    eps=[(d,m) for d in train for m in members]
    pools=[]; cuts=[]
    for k in range(3+len(days)):
        mode=MODES[min(2,k)]
        env=prev.environment(source,mode,train,profiles[max(0,k-2)])
        env.reset(eps)
        samples=[]
        for _ in range(6):
            for t in range(12):
                obs,_=advance(env,fb,1.,floor)
            samples.append(np.sort(obs[:,0]))
        pool=np.stack(samples)
        priorities=np.stack([rank(v,v) for v in pool])
        pools.append(pool)
        cuts.append(np.quantile(priorities,np.array(QS)/100,axis=1).T)
    with np.load(prev.REF.OUT/"calibration.npz") as z:
        np.testing.assert_array_equal(pools[0],z["nh4"])
    with np.load(prev.replay.prev.old.OUT/"cutoffs.npz") as z:
        np.testing.assert_array_equal(cuts[0].T,z["nh4"])
    pools,cuts=np.stack(pools),np.stack(cuts)
    manifest=io.StringIO()
    w=csv.writer(manifest,lineterminator="\n")
    w.writerow(["world","excluded_day","stage","reference_sha256",*[f"q{q}" for q in QS]])
    for k,pool in enumerate(pools):
        for j,v in enumerate(pool):
            w.writerow([MODES[min(3,k)],days[k-3] if k>=3 else "",j+1,hashlib.sha256(v.tobytes()).hexdigest(),*cuts[k,j]])
    path=HERE/"thresholds.csv"
    if path.exists():
        assert path.read_text()==manifest.getvalue()
    else:
        path.write_text(manifest.getvalue())
    RAW.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(RAW/"calibration.part.npz",pools=pools,cuts=cuts,profiles=profiles,day=days)
    (RAW/"calibration.part.npz").replace(RAW/"calibration.npz")
    print("Frozen and verified",pools.shape,cuts.shape,flush=True)


def policies(env,floor,fb,days,world_id,pools,cuts):
    episodes=[(d,m) for d in days for m in range(5)]
    n=len(episodes)
    obs=env.reset(episodes*11)
    actions=np.zeros((11,n,6),bool)
    trace=[]
    for t in range(95):
        j=t//12-1
        if 12<=t<84 and t%12==0:
            nh=obs[:,0].reshape(11,len(days),5)
            for d in range(len(days)):
                k=world_id if world_id<3 else 3+d
                for start,table in ((1,0),(6,k)):
                    scores=rank(pools[table,j],nh[start:start+5,d,:])
                    actions[start:start+5,5*d:5*d+5,j]=scores<=cuts[table,j,:,None]
        scale=np.where(actions[:,:,j].ravel(),.9,1.) if 12<=t<84 else 1.
        obs,v=advance(env,fb,scale,floor)
        trace.append(v.reshape(11,n,3))
    return np.stack(trace,axis=2),actions


def evaluate(fit):
    source,floor,fb,_,_,days,profiles=setup()
    source.dyn,digest=prev.replay.dynamics(source,fit)
    with np.load(RAW/"calibration.npz") as z:
        pools,cuts=z["pools"],z["cuts"]
        np.testing.assert_array_equal(z["day"],days)
        np.testing.assert_array_equal(z["profiles"],profiles)
    paths=[]; decisions=[]
    with np.load(ROOT/f"e1137/fit_{fit}.npz") as z:
        old=z["trace"]; old_actions=z["actions"]; arms=z["arm"]
        assert z["digest"]==digest
    for i,mode in enumerate(MODES):
        env=prev.environment(source,mode if i<3 else "recorded",days,profiles[0])
        if i==3:
            for j,d in enumerate(days):
                env.day_data[d]=dict(env.day_data[d],frac=profiles[1+j])
        trace,actions=policies(env,floor,fb,days,i,pools,cuts)
        u=prev.replay.uniform(env,fb,floor,days)
        if i<3:
            keep=np.flatnonzero(np.isin(arms,["B","N"]))
            np.testing.assert_array_equal(trace[:6],old[i,keep])
            np.testing.assert_array_equal(actions[:6],old_actions[i,keep,:,1:])
            np.testing.assert_array_equal(u,old[i,arms=="U"])
        if i==0:
            np.testing.assert_array_equal(trace[1:6],trace[6:])
        paths.append(np.concatenate((trace,u)))
        decisions.append(actions)
    tmp=RAW/f"fit_{fit}.part.npz"
    np.savez_compressed(tmp,day=days,digest=digest,world=MODES,arm=["B"]+["old"]*5+["new"]*5+["U"]*7,
                        setting=[0,*QS,*QS,*prev.replay.DEPTH],trace=paths,actions=decisions)
    tmp.replace(RAW/f"fit_{fit}.npz")
    print("complete",fit,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("job",choices=("freeze","eval"))
    p.add_argument("fit",nargs="?",type=int)
    a=p.parse_args()
    if a.job=="freeze" and a.fit is None:
        freeze()
    elif a.job=="eval" and a.fit in prev.replay.prev.SEEDS:
        evaluate(a.fit)
    else:
        p.error("Unexpected fit")
