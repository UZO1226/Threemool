"""Freeze within-world ranks on training days and replay unmodified F/H/N scores."""
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e1166"))
from curves import ROOT,REF,KINDS,worlds,GRID,ARMS,OLD
OUT=Path(os.getenv("E1167_OUT",ROOT/"e1167"))


def freeze():
    torch.set_num_threads(1)
    _,_,source,floor=REF.T.base.world("raw")
    source.dyn,_=REF.load_dynamics(source,0)
    fb=joblib.load(ROOT/"e225/feedback.joblib")
    with np.load(ROOT/"e1112/train.npz") as z:
        days,members,recorded=z["day"],z["member"],z["state"][:,1:]
    assert len(days)==81 and len(members)==4
    profile=np.mean([source.day_data[d]["frac"] for d in days],axis=0)
    episodes=[(d,m) for d in days for m in members]
    bank=REF.bank()
    OUT.mkdir(parents=True,exist_ok=True)
    for mode in ("recorded","clock"):
        env=worlds.environment(source,mode,days,profile)
        obs=env.reset(episodes)
        history=[obs[:,0].copy() for _ in range(4)]
        states=[]
        for t in range(72):
            history=[*history[1:],obs[:,0].copy()]
            obs,_=REF.T.p.advance(env,fb,1.,floor)
            if (t+1)%12==0:
                states.append(np.column_stack([obs,obs[:,0]-history[-1],obs[:,0]-history[0]]))
        x=np.stack(states,axis=1)
        pool={"nh4":np.sort(x[:,:,0].T)}
        distributions=[]
        for kind in KINDS:
            sig=None
            if kind!="nh4":
                sig=REF.signals(bank[kind],x).reshape(len(episodes),6,32)
                pool[kind]=np.sort(sig.transpose(1,2,0),axis=-1)
            stage=[REF.decision_score(kind,x[:,j],None if sig is None else sig[:,j],pool,j) for j in range(6)]
            distributions.append(np.sort(stage,axis=-1))
        scores=np.stack(distributions)
        if mode=="recorded":
            np.testing.assert_array_equal(x,recorded)
            with np.load(REF.OUT/"calibration.npz") as old,np.load(ROOT/"e1165/cal.npz") as rule:
                for k in KINDS:np.testing.assert_array_equal(pool[k],old[k])
                np.testing.assert_array_equal(scores,rule["score"])
        else:
            with np.load(ROOT/"e1138/calibration.npz") as old:
                np.testing.assert_array_equal(pool["nh4"],old["pools"][2])
        np.savez_compressed(OUT/f"cal_{mode}.npz",day=days,member=members,profile=profile,
                            state=x,scores=scores,threshold=np.quantile(scores,GRID/100,axis=-1),**pool)
        print("frozen and verified",mode,flush=True)


def run(fit):
    torch.set_num_threads(1)
    with np.load(OUT/"cal_clock.npz") as z:
        thresholds=z["threshold"]; ref={k:z[k] for k in KINDS}
        profile=z["profile"]; train=z["day"]
    _,_,source,floor=REF.T.base.world("raw")
    source.dyn,digest=worlds.replay.dynamics(source,fit)
    fb=joblib.load(ROOT/"e225/feedback.joblib"); bank=REF.bank()
    with np.load(ROOT/f"e1138/fit_{fit}.npz") as old:
        days=old["day"]; assert max(train)<min(days) and old["digest"]==digest
        labels=list(zip(old["arm"],old["setting"]))
        ids=[0,*[labels.index(("new",q)) for q in (20,25,35)]]
        prior=old["trace"][2,ids]
        prior_flags=old["actions"][2,ids]
    env=worlds.environment(source,"clock",days,profile)
    eps=[(d,m) for d in days for m in range(5)]
    mats=[]; codes=[]
    for start in range(0,len(GRID),len(OLD.QUANTILES)):
        block=thresholds[start:start+len(OLD.QUANTILES)]
        slots=OLD.QUANTILES[:len(block)]
        rules=[("B",0,False)]+[(a,i,True) for a in ARMS for i in slots]
        cuts={k:block[:,a] for a,k in enumerate(KINDS)}
        obs=env.reset(eps*len(rules))
        path,flags=OLD.replay_rules(env,floor,fb,obs,rules,bank,ref,cuts,{},len(eps))
        np.testing.assert_array_equal(path[0],prior[0])
        traces=path[1:].reshape(3,len(slots),135,95,3)
        issued=flags[1:,:,1:].reshape(3,len(slots),135,6)
        for j,q in enumerate(GRID[start:start+len(block)]):
            if q in (20,25,35):
                k=1+(20,25,35).index(q)
                np.testing.assert_array_equal(traces[2,j],prior[k])
                np.testing.assert_array_equal(issued[2,j],prior_flags[k])
        mats.append(REF.metrics(traces))
        codes.append(issued@(1<<np.arange(6)))
    metrics=np.concatenate(mats,axis=1)
    code=np.concatenate(codes,axis=1)
    neutral=REF.metrics(prior[0])
    with np.load(ROOT/f"e1164/fit_{fit}.npz") as lib:
        np.testing.assert_array_equal(days,lib["day"])
        assert digest==lib["digest"]
        table=lib["library"][1]
        np.testing.assert_array_equal(metrics,table[code,np.arange(135)])
        np.testing.assert_array_equal(neutral,table[0])
    tmp=OUT/f"fit_{fit}.part.npz"
    np.savez_compressed(tmp,day=days,fit=fit,digest=digest,q=GRID,arm=ARMS,code=code,metrics=metrics,neutral=neutral)
    tmp.replace(OUT/f"fit_{fit}.npz")
    print(fit,"verified recalibrated N and all schedule metrics",flush=True)


if __name__=="__main__":
    freeze() if sys.argv[1]=="freeze" else run(int(sys.argv[1]))
