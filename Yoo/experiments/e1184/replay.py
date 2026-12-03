"""Compare two fixed transition families on matched training rows and logged actions."""
from pathlib import Path
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer
import joblib

HERE = Path(__file__).resolve().parent
ROOT = Path("/home/jio/fcsrl_src/results")
OUT = Path(os.getenv("E1184_OUT",ROOT/"e1184"))
TABLES = Path(os.getenv("E1184_TABLES",HERE))
sys.path.insert(0,str(HERE.parent/"e1130"))
from smooth import coefficients,dw
spec = importlib.util.spec_from_file_location("calendar_blocks", HERE.parent/"e1121/report.py")
blocks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(blocks)
SEED = 1184


def load():
    with np.load(ROOT/"e1182/support.npz") as z:
        train,days=np.split(z["days"],[84])
    split=json.loads((HERE.parent/"e30/data_manifest.json").read_text())["splits"]
    exclude=set(split["val"]+split["test"]+[d for i,d in enumerate(split["train"]) if i//7 in (3,7,11,15,19,23)])
    assert len(days)==20 and train[-1]<days[0] and not exclude.intersection([*train,*days])
    source=pd.read_pickle(ROOT/"e139/main/prefix108/prepared/data.pkl")
    assert set(train)<=set(source["days"]["train"]) and not set(days)&set(source["days"]["train"])
    frame=source["data"]
    return train,days,pd.concat([frame.loc[str(d)] for d in [*train,*days]])


def basis(model,x):
    xm,xs,transform,_=model
    standard=(x-xm)/xs
    return np.column_stack([np.ones(len(x)),standard,transform.transform(standard[:,:14])])


def fit(frame,train):
    x,y=dw.build_arrays(frame,train)
    assert x.shape==(84*95,24)
    # e30 uses val only for reporting after fitting. Keep that reporting on train here.
    dw.train_gbm(frame,dict(train=train,val=train),OUT/"tree.pkl",seed=SEED)
    tree=dw.GBMDynamics(OUT/"tree.pkl")
    models=[]
    for m in range(5):
        idx=np.random.RandomState(SEED*100+m).choice(len(x),int(.8*len(x)),replace=False)
        xt=x[idx]
        xm,xs=xt.mean(0),xt.std(0)
        xs[xs<1e-8]=1.
        transform=SplineTransformer(degree=2,n_knots=5,include_bias=False,extrapolation="constant")
        transform.fit(((xt-xm)/xs)[:,:14])
        coef=coefficients(basis((xm,xs,transform,None),xt),y[idx])
        models.append((xm,xs,transform,coef))
    joblib.dump(models,OUT/"spline.pkl")
    return tree,models


def replay(frame,days,tree,models):
    state,exo,zone=[np.stack([frame.loc[str(d),cols].to_numpy(float) for d in days])
                    for cols in (dw.STATE,dw.EXO,dw.ZONES)]
    assert state.shape==(20,96,5)
    forecast=np.empty((2,5,20,95,5))
    one=np.empty((2,5,20,47))
    for family in range(2):
        for m in range(5):
            prev=state[:,0].copy()
            for t in range(95):
                air=zone[:,t]
                x=dw.features(prev,exo[:,t],air,zone[:,max(0,t-1)])
                if t>=48:
                    x=np.vstack([x,dw.features(state[:,t],exo[:,t],air,zone[:,t-1])])
                if family==0:
                    delta=tree.delta(x,np.full(len(x),m))
                else:
                    delta=basis(models[m],x)@models[m][-1]
                nxt=np.clip(x[:,:5]+delta,0,tree.hi)
                prev=nxt[:len(days)]
                forecast[family,m,:,t]=prev
                if t>=48:
                    one[family,m,:,t-48]=nxt[len(days):,0]-state[:,t,0]
    return state,forecast,one


def daily(path,step,state):
    nh=path[:,:,:,0]
    err=(nh.mean(axis=(0,2))-state[:,1:,0].mean(1))
    drift=step.mean(0)-np.diff(state[:,48:,0],axis=1)
    nh_minutes=15*((nh>4).sum(2).mean(0)-(state[:,1:,0]>4).sum(1))
    do_minutes=15*((path[:,:,:,2:].max(-1)>2).sum(2).mean(0)-(state[:,1:,2:].max(-1)>2).sum(1))
    return np.stack([abs(err),err,drift.mean(1),abs(drift).mean(1),nh_minutes,do_minutes],axis=1)


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    TABLES.mkdir(exist_ok=True,parents=True)
    train,days,frame=load()
    tree,models=fit(frame,train)
    state,forecast,one=replay(frame,days,tree,models)
    past_path,past_step=[],[]
    for fit_id in range(113101,113109):
        with np.load(ROOT/f"e1170/dev_raw_{fit_id}.npz") as z:
            idx=np.searchsorted(z["day"],days)
            np.testing.assert_array_equal(z["day"][idx],days)
            np.testing.assert_array_equal(z["truth"][idx],state)
            past_path.extend(z["morning"][idx].transpose(1,0,2,3))
        with np.load(ROOT/f"e1171/dev_raw_{fit_id}.npz") as z:
            np.testing.assert_array_equal(z["day"][idx],days)
            assert z["columns"][0]=="measured"
            past_step.extend(z["step"][idx,:,:,0].transpose(1,0,2))
    daily_data=np.stack([daily(forecast[i],one[i],state) for i in range(2)]
                        +[daily(np.array(past_path),np.array(past_step),state)])
    assert np.isfinite(daily_data).all()
    np.savez_compressed(OUT/"replay.npz",days=days,train=train,state=state,forecast=forecast,one=one,daily=daily_data)
    names=("tree84","spline84","archived_tree108")
    metrics=("day_nh_mae","day_nh_bias","pm_step_bias","pm_step_mae","nh_minutes_bias","do_minutes_bias")
    w=blocks.weights(days)
    rows=[]
    def record(name,data):
        estimates=w@data
        for j,metric in enumerate(metrics):
            rows.append((name,metric,estimates[0,j],*np.quantile(estimates[1:,j],[.025,.975])))
    for name,values in zip(names,daily_data):
        record(name,values)
    for i in (0,2):
        record("spline_minus_"+names[i],daily_data[1]-daily_data[i])
    result=pd.DataFrame(rows,columns=["family","metric","point","lo","hi"])
    result.to_csv(TABLES/"summary.csv",index=False)
    gaps=result[(result.metric=="day_nh_mae") & result.family.str.startswith("spline_minus")]
    verdict="inferior" if (gaps.lo>0).any() else ("eligible" if (gaps.hi<=.05).all() and (gaps.point<=.05).all() else "inconclusive")
    (TABLES/"verdict.json").write_text(json.dumps(dict(fidelity=verdict,dates=len(days)),indent=2)+"\n")
    print(result.to_string(index=False),verdict,flush=True)


if __name__=="__main__":
    run()
