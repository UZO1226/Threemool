"""Distance of the first recorded-state reduction command to earlier logged actions."""
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e1149"))
from branch import TIMES, base, initialize

ROOT = base.ROOT
OUT = Path(os.environ.get("E1176_OUT", ROOT/"e1176"))
TABLES = Path(os.environ.get("E1176_TABLES", HERE))
spec = importlib.util.spec_from_file_location("calendar_stats",HERE.parent/"e1121/report.py")
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)
NAMES = ("logged","neutral","cut")
COLUMNS = [0,1,2,3,4,5,6,9,10]
K_VALUES = (5,10,20,81)


def observations():
    env,floor,controller = base.setup()
    with np.load(ROOT/"e1150/inputs.npz") as z:
        train,dev,state = z["train"],z["day"],z["states"]
    dates = np.r_[train,dev]
    assert len(train)==81 and len(dev)==54 and (dates[1:]>dates[:-1]).all()
    env.reset([(day,0) for day in dates])
    features,actions=[],[]
    for j,t in enumerate(TIMES):
        initialize(env,t)
        obs=env.obs()
        np.testing.assert_array_equal(obs[81:],state[:,j,:11])
        features.append(obs[:,COLUMNS])
        actual=env.x["zone"][:,t]
        np.testing.assert_allclose(actual.sum(1),env.x["air"][:,t],atol=1e-5)
        group=[actual]
        for scale in (1.,.9):
            initialize(env,t)
            _,info=base.advance(env,controller,scale,floor)
            np.testing.assert_allclose(env.prev_zone.sum(1),info[:,0],atol=1e-5)
            np.testing.assert_allclose(env.prev_zone,info[:,0,None]*env.x["frac"][:,t])
            group.append(env.prev_zone.copy())
        actions.append(group)
    inputs=np.stack(features,axis=1).astype(float)
    commands=np.transpose(actions,(1,2,0,3))
    assert inputs.shape==(135,6,9) and commands.shape==(3,135,6,5)
    assert np.isfinite(inputs).all() and np.isfinite(commands).all()
    return dates,inputs,commands


def measure(features,commands):
    train=features[:81]
    flat=train.reshape(-1,train.shape[-1])
    center,sd=flat.mean(0),flat.std(0)
    assert (sd>0).all()
    scaled=(features-center)/sd
    nearest=[]
    distances=np.empty((len(K_VALUES),2,3,54,6))
    for j in range(6):
        order=np.argsort(cdist(scaled[81:,j],scaled[:81,j]),axis=1,kind="stable")
        nearest.append(order)
        logged=commands[0,:81,j]
        diff=commands[:,81:,j,None,:]-logged[order][None]
        for ik,k in enumerate(K_VALUES):
            local=diff[:,:,:k,:]
            distances[ik,0,:,:,j]=np.abs(local).sum(-1).min(-1)
            distances[ik,1,:,:,j]=np.abs(local.sum(-1)).min(-1)
    return np.stack(nearest,axis=1),distances


def main():
    dates,x,actions=observations()
    order,dist=measure(x,actions)
    w=stats.weights(dates[108:])
    rows=[]
    for ik,k in enumerate(K_VALUES):
        for metric_id,metric in enumerate(("zones","total")):
            arr=dist[ik,metric_id]
            ref=np.sort(arr[0,:27].ravel())
            threshold=ref[int(np.ceil(.9*len(ref)))-1]
            for label,series in (("distance",arr[:,27:]),("above",arr[:,27:]>threshold)):
                mean=series.mean(-1)
                for name,values in zip((*NAMES,"cut-neutral","neutral-logged","cut-logged"),
                                       (*mean,mean[2]-mean[1],mean[1]-mean[0],mean[2]-mean[0])):
                    point,lo,hi,n=stats.summary(w@values)
                    rows.append([k,metric,label,name,threshold,point,lo,hi,n])
                    if (k,metric,label,name)==(10,"zones","distance","cut-neutral"):
                        decision="farther" if lo>0 else "closer" if hi<0 else "unresolved"
    OUT.mkdir(parents=True,exist_ok=True)
    TABLES.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(OUT/"actions.npz",day=dates,x=x,actions=actions,order=order,dist=dist,k=K_VALUES,
                        names=NAMES,weight=w,times=TIMES)
    pd.DataFrame(rows,columns=["k","metric","stat","arm","radius","point","lo","hi","draws"]).to_csv(TABLES/"summary.csv",index=False)
    (TABLES/"verdict.json").write_text(json.dumps({"primary":decision},indent=2)+"\n")


if __name__=="__main__":
    main()
