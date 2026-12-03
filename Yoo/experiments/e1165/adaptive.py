"""Use the last observed air flow to set a quantile for the frozen safety score."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
import joblib

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e1137"))
import worlds
REF,ROOT=worlds.REF,worlds.ROOT
OUT=Path(os.getenv("E1165_OUT",ROOT/"e1165"))
ARMS=("neutral","F","F_air","H","H_air","N","N_air")
KINDS=("feasibility","head","nh4")
MODES=("recorded","clock")


def calibration():
    torch.set_num_threads(1)
    bank=REF.bank()
    with np.load(ROOT/"e1112/train.npz") as z, np.load(REF.OUT/"calibration.npz") as ref:
        x=z["state"][:,1:]
        days=z["day"]
        np.testing.assert_array_equal(days,ref["day"])
        values=[]
        for kind in KINDS:
            sig=None if kind=="nh4" else REF.signals(bank[kind],x).reshape(324,6,32)
            values.append([np.sort(REF.decision_score(kind,x[:,j],None if sig is None else sig[:,j],ref,j)) for j in range(6)])
        air=np.sort(x[:,:,10].ravel())
    with np.load(ROOT/"e1121/cutoffs.npz") as z:
        np.testing.assert_allclose(np.quantile(values,.2,axis=-1),[z[k][0] for k in KINDS],rtol=0,atol=1e-14)
    assert x.shape==(324,6,13) and len(days)==81 and np.isfinite(air).all()
    OUT.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(OUT/"cal.npz",day=days,score=values,air=air)


def run(fit):
    torch.set_num_threads(1)
    bank=REF.bank()
    with np.load(OUT/"cal.npz") as z:
        train,distribution,air=z["day"],z["score"],z["air"]
    with np.load(REF.OUT/"calibration.npz") as z:
        ref=dict(z)
    with np.load(ROOT/"e1121/cutoffs.npz") as z:
        fixed=np.stack([z[k][0] for k in KINDS])
    _,_,source,floor=REF.T.base.world("raw")
    source.dyn,digest=worlds.replay.dynamics(source,fit)
    fb=joblib.load(ROOT/"e225/feedback.joblib")
    with np.load(ROOT/f"e1137/fit_{fit}.npz") as z:
        days=z["day"]
        assert digest==z["digest"] and max(train)<min(days)
        labels=list(zip(z["arm"],z["setting"]))
        ix=[labels.index(x) for x in [("B",0),("F",20),("H",20),("N",20)]]
        original=z["trace"][[0,2]][:,ix]
        old_flags=z["actions"][[0,2]][:,ix,:,1:]
        clock=z["frac"][2,0]
    episodes=[(d,m) for d in days for m in range(5)]
    n=len(episodes)
    all_trace=[]; all_flags=[]; all_scores=[]; all_air=[]
    for w,mode in enumerate(MODES):
        env=worlds.environment(source,mode,days,clock)
        obs=env.reset(episodes*len(ARMS))
        hist=[obs[:,0].copy() for _ in range(4)]
        trace=np.empty((len(ARMS),n,95,3))
        flags=np.zeros((len(ARMS),n,6),bool)
        score=np.zeros_like(flags,dtype=float)
        air_at=np.zeros_like(score)
        for t in range(95):
            j=t//12-1
            if t%12==0 and 0<=j<6:
                x=np.column_stack([obs,obs[:,0]-hist[-1],obs[:,0]-hist[0]]).reshape(len(ARMS),n,13)
                np.testing.assert_allclose(x[:,:,10].ravel(),env.prev_air/9000,atol=1e-7)
                air_at[:,:,j]=x[:,:,10]
                for a,kind in enumerate(KINDS):
                    start=1+2*a
                    batch=x[start:start+2].reshape(-1,13)
                    unique,idx=np.unique(batch,axis=0,return_inverse=True)
                    sig=None if kind=="nh4" else REF.signals(bank[kind],unique)
                    values=REF.decision_score(kind,unique,sig,ref,j)[idx].reshape(2,n)
                    score[start:start+2,:,j]=values
                    flags[start,:,j]=values[0]<=fixed[a,j]
                    q=.4*REF.percentile(air,x[start+1,:,10])
                    flags[start+1,:,j]=values[1]<=np.quantile(distribution[a,j],q)
            scale=np.where(flags[:,:,j].ravel(),.9,1.) if 0<=j<6 else 1.
            hist=[*hist[1:],obs[:,0].copy()]
            obs,val=REF.T.p.advance(env,fb,scale,floor)
            trace[:,:,t]=val.reshape(len(ARMS),n,3)
        ids=[0,1,3,5]
        np.testing.assert_array_equal(trace[ids],original[w])
        np.testing.assert_array_equal(flags[ids],old_flags[w])
        assert np.isfinite(trace).all()
        all_trace.append(trace); all_flags.append(flags); all_scores.append(score); all_air.append(air_at)
    tmp=OUT/f"fit_{fit}.part.npz"
    np.savez_compressed(tmp,day=days,fit=fit,world=MODES,arm=ARMS,digest=digest,
                        trace=all_trace,flags=all_flags,score=all_scores,prev_air_norm=all_air)
    tmp.replace(OUT/f"fit_{fit}.npz")
    print(fit,"original neutral/F/H/N paths and flags exact in both worlds",flush=True)


if __name__=="__main__":
    calibration() if sys.argv[1]=="calibrate" else run(int(sys.argv[1]))
