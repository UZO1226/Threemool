"""Independently replay one day and recount daily errors and threshold crossings."""
import json
import joblib
import numpy as np
import pandas as pd

from replay import OUT, TABLES, ROOT, dw, load, blocks

train,days,frame=load()
with np.load(OUT/"replay.npz") as z:
    np.testing.assert_array_equal(days,z["days"])
    np.testing.assert_array_equal(train,z["train"])
    measured,forecast,one,stored=(z[k] for k in ("state","forecast","one","daily"))
tree=dw.GBMDynamics(OUT/"tree.pkl")
models=joblib.load(OUT/"spline.pkl")
np.testing.assert_allclose(tree.hi,frame.loc[np.isin(frame.index.date,pd.to_datetime(train).date),dw.STATE].max()*1.1)
d=days[-1]
g=frame.loc[d]
zone=g[dw.ZONES].to_numpy()
exo=g[dw.EXO].to_numpy()
for family in range(2):
    m=4
    x0=measured[-1,0].copy()
    def advance(x0,t):
        x=np.r_[x0,exo[t],zone[t]/1000,zone[max(t-1,0)]/1000][None]
        if family:
            xm,xs,spline,coef=models[m]
            normalized=(x-xm)/xs
            delta=coef[0]+normalized@coef[1:25]+spline.transform(normalized[:,:14])@coef[25:]
        else:
            delta=np.array([mdl.predict(x)[0] for mdl in tree.models[m]])
        return np.clip((x0+delta).ravel(),0,tree.hi)
    for t in range(95):
        x0=advance(x0,t)
        np.testing.assert_allclose(x0,forecast[family,m,-1,t],atol=1e-8,rtol=0)
        if t>=48:
            y=measured[-1,t]
            np.testing.assert_allclose(advance(y,t)[0]-y[0],one[family,m,-1,t-48],atol=1e-9)
for family in range(3):
    if family<2:
        paths, steps = forecast[family],one[family]
    else:
        past, changes=[],[]
        for fit in range(113101,113109):
            with np.load(ROOT/f"e1170/dev_raw_{fit}.npz") as z:
                ix=[list(z["day"]).index(d) for d in days]
                past.append(z["morning"][ix].swapaxes(0,1))
            with np.load(ROOT/f"e1171/dev_raw_{fit}.npz") as z:
                changes.append(z["step"][ix,:,:,0].swapaxes(0,1))
        paths=np.concatenate(past)
        steps=np.concatenate(changes)
    for i in range(len(days)):
        truth=measured[i,1:]
        v=paths[:,i]
        err=v[...,0].mean()-truth[:,0].mean()
        drift=steps[:,i].mean(0)-np.diff(measured[i,48:,0])
        nh=np.mean([np.count_nonzero(tr[:,0]>4) for tr in v])-np.count_nonzero(truth[:,0]>4)
        do=np.mean([np.count_nonzero(np.any(tr[:,2:]>2,axis=1)) for tr in v])-np.count_nonzero(np.any(truth[:,2:]>2,axis=1))
        np.testing.assert_allclose(stored[family,i],[abs(err),err,drift.mean(),abs(drift).mean(),15*nh,15*do],atol=1e-10)
w=blocks.weights(days)
table=pd.read_csv(TABLES/"summary.csv")
for name,data in zip(("tree84","spline84","archived_tree108","spline_minus_tree84","spline_minus_archived_tree108"),
                     (*stored,stored[1]-stored[0],stored[1]-stored[2])):
    vals=w@data
    ref=np.vstack([data.mean(0),np.percentile(vals[1:],[2.5,97.5],axis=0)]).T
    np.testing.assert_allclose(table.loc[table.family==name,["point","lo","hi"]],ref,atol=1e-10)
print("Two single-member 95-step paths and 47 measured-state increments, 60 day/model rows, 30 interval rows verified.")
