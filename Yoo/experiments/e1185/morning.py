"""Evaluate three scheduled measured-state updates in each frozen transition model."""
from pathlib import Path
import os
import sys
import json

import joblib
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e1184"))
import replay as previous

ROOT=previous.ROOT
OUT=Path(os.getenv("E1185_OUT",ROOT/"e1185"))
TABLES=Path(os.getenv("E1185_TABLES",HERE))
ARMS=("none","nh4","other","all")
FAMILIES=("tree","spline")
TIMES=(12,24,36)
ENDPOINTS=(12,24,36,48)


def simulate():
    _,days,frame=previous.load()
    dw=previous.dw
    states,exo,zone=[np.stack([frame.loc[d,cols].to_numpy(float) for d in days])
                     for cols in (dw.STATE,dw.EXO,dw.ZONES)]
    tree=dw.GBMDynamics(ROOT/"e1184/tree.pkl")
    models=joblib.load(ROOT/"e1184/spline.pkl")
    paths=np.empty((2,4,5,len(days),48,5))
    for f in range(2):
        for m in range(5):
            state=np.repeat(states[None,:,0],4,axis=0)
            for t in range(48):
                if t in TIMES:
                    state[1,:,0]=states[:,t,0]
                    state[2,:,1:]=states[:,t,1:]
                    state[3]=states[:,t]
                batch=state.reshape(-1,5)
                features=dw.features(batch,np.tile(exo[:,t],(4,1)),
                    np.tile(zone[:,t],(4,1)),np.tile(zone[:,max(0,t-1)],(4,1)))
                if f==0:
                    step=tree.delta(features,np.full(len(batch),m))
                else:
                    step=previous.basis(models[m],features)@models[m][-1]
                state=np.clip(batch+step,0,tree.hi).reshape(state.shape)
                paths[f,:,m,:,t]=state
    with np.load(ROOT/"e1184/replay.npz") as z:
        np.testing.assert_array_equal(days,z["days"])
        np.testing.assert_array_equal(states,z["state"])
        np.testing.assert_allclose(paths[:,0],z["forecast"][:,:,:,:48],atol=1e-9,rtol=0)
    for arm in range(1,4):
        np.testing.assert_array_equal(paths[:,arm,:,:,:12],paths[:,0,:,:,:12])
    return days,states[:,1:49],paths


def summarize(days,truth,paths):
    daily_error=np.abs(paths[...,0].mean(2)-truth[None,None,:,:,0])
    daily=np.concatenate([daily_error[...,np.array(ENDPOINTS)-1],daily_error.mean(-1,keepdims=True)],axis=-1)
    weights=previous.blocks.weights(days)
    rows=[]
    for f,name in enumerate(FAMILIES):
        conditions=[*zip(ARMS,daily[f]),("other_minus_nh4",daily[f,2]-daily[f,1]),
                    ("none_minus_nh4",daily[f,0]-daily[f,1])]
        for label,values in conditions:
            samples=weights@values
            for j,metric in enumerate(("3h","6h","9h","12h","all48")):
                lo,hi=np.quantile(samples[1:,j],[.025,.975])
                rows.append((name,label,metric,samples[0,j],lo,hi))
    return pd.DataFrame(rows,columns=("family","condition","time","point","lo","hi"))


def main():
    days,truth,paths=simulate()
    table=summarize(days,truth,paths)
    primary=table[(table.family=="spline") & (table.time=="12h") &
                  table.condition.isin(["other_minus_nh4","none_minus_nh4"])]
    assert len(primary)==2 and np.isfinite(paths).all()
    verdict="supported" if (primary.lo>0).all() else ("opposite" if (primary.hi<0).any() else "inconclusive")
    OUT.mkdir(parents=True,exist_ok=True)
    TABLES.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(OUT/"morning.npz",days=days,truth=truth,paths=paths,conditions=ARMS,families=FAMILIES)
    table.to_csv(TABLES/"summary.csv",index=False)
    (TABLES/"verdict.json").write_text(json.dumps(dict(verdict=verdict,dates=len(days)),indent=2)+"\n")
    print(table[table.time=="12h"].to_string(index=False),verdict)


if __name__=="__main__":
    main()
