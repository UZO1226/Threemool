"""Hindsight upper bound for day-specific versus constant actuator scale weights."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

SCALES = (800, 900, 1000, 1100, 1250)
WORLDS = ("raw", "refit")
FIELDS = ["air", "nh", "do"]


def daily(root):
    truth = pd.read_csv(root / "points.csv").query("arm=='shield_actor'").set_index(["prefix","seed","model","value"])
    records = []
    for p,s,m,v in product((108,148), range(10,15), WORLDS, SCALES):
        with np.load(root / m / f"p{p}_s{s}" / f"shield_actor_{v}.npz") as z:
            d = pd.DataFrame(dict(day=z["day"], member=z["member"], air=.25*z["air"].sum(axis=1),
                                  nh=15*(z["nh4"]>4).sum(axis=1), do=15*(z["max_do"]>2).sum(axis=1)))
            assert z["air"].shape==(200,95) and not d.duplicated(["day","member"]).any()
        assert d.groupby("day").member.nunique().eq(5).all() and d.day.nunique()==40
        np.testing.assert_allclose(d[FIELDS].mean(), truth.loc[(p,s,m,v),FIELDS].to_numpy(float), atol=1e-8, rtol=0)
        frame = d.groupby("day")[FIELDS].mean().reset_index()
        records.append(frame.assign(prefix=p,seed=s,model=m,scale=v))
    return pd.concat(records,ignore_index=True)


def arrays(frame):
    days = sorted(frame.day.unique())
    index=pd.MultiIndex.from_product([days,SCALES,WORLDS],names=["day","scale","model"])
    values=frame.set_index(index.names).loc[index,FIELDS].to_numpy().reshape(len(days),len(SCALES),2,3)
    return values


def contrast(values, weights, reference=2):
    base = values[:,reference].mean(axis=0)
    change = np.einsum("dk,dkmf->mf",weights,values-values[:,reference:reference+1])/len(values)
    gain = -100*change[:,0]/base[:,0]
    return gain, change


def solve(values, varying, reference=2):
    n,k,m,_ = values.shape
    base=values[:,reference].mean(axis=0)
    diff=(values-values[:,reference:reference+1])/n
    if not varying:
        diff=diff.sum(axis=0,keepdims=True)
    count=diff.shape[0]
    size=count*k+1
    constraints=[]
    sums=np.zeros((count,size))
    sums[:,:-1]=np.kron(np.eye(count),np.ones(k))
    constraints.append(LinearConstraint(sums,1,1))
    limits=np.zeros((3*m,size))
    for j in range(m):
        for f in range(3):
            idx=3*j+f
            limits[idx,:-1]=diff[:,:,j,f].ravel()
            if f==0:
                limits[idx,:-1]*=100/base[j,0]
                limits[idx,-1]=1
    constraints.append(LinearConstraint(limits,-np.inf,0))
    c=np.zeros(size)
    c[-1]=-1
    bounds=Bounds(np.r_[np.zeros(size-1),-np.inf],np.r_[np.ones(size-1),np.inf])
    integer=np.r_[np.full(size-1,int(varying)),0]
    res=milp(c,integrality=integer,bounds=bounds,constraints=constraints,options={"mip_rel_gap":1e-8})
    if not res.success:
        raise RuntimeError(res.message)
    weights=res.x[:-1].reshape(count,k)
    if varying:
        np.testing.assert_allclose(weights,weights.round(),atol=1e-6)
        weights=weights.round()
    weights=np.broadcast_to(weights,(n,k))
    gain,change=contrast(values,weights,reference)
    assert change[:,1:].max()<1e-6
    np.testing.assert_allclose(gain.min(),-res.fun,atol=1e-6)
    return weights


def run(root,out):
    out.mkdir(exist_ok=True,parents=True)
    frame=daily(root)
    frame.to_csv(out/"daily.csv",index=False)
    rows=[]
    traces=[]
    for (prefix,seed),cell in frame.groupby(["prefix","seed"]):
        days=sorted(cell.day.unique())[20:]
        v=arrays(cell[cell.day.isin(days)])
        fixed=[]
        for arm in np.eye(len(SCALES)):
            w=np.broadcast_to(arm,v.shape[:2])
            gain,d=contrast(v,w)
            if d[:,1:].max()<=1e-9:
                fixed.append((gain.min(),w))
        methods={"fixed":max(fixed,key=lambda x:x[0])[1],"mixture":solve(v,False),"daily":solve(v,True)}
        for name,w in methods.items():
            gain,d=contrast(v,w)
            for j,m in enumerate(WORLDS):
                rows.append(dict(prefix=prefix,seed=seed,method=name,model=m,saving_pct=gain[j],
                                 air=d[j,0],nh=d[j,1],do=d[j,2]))
            for i,day in enumerate(days):
                traces.append(dict(prefix=prefix,seed=seed,method=name,day=day,**dict(zip(map(str,SCALES),w[i]))))
    scores=pd.DataFrame(rows)
    scores.to_csv(out/"metrics.csv",index=False)
    pd.DataFrame(traces).to_csv(out/"weights.csv",index=False)
    v=scores.groupby(["prefix","seed","method"]).saving_pct.min().unstack()
    v["advantage"]=v.daily-v.mixture
    v["pass"]=(v.daily>=.5)&(v.advantage>=.5)
    v.to_csv(out/"verdict.csv")
    print(v.round(2).to_string())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    run(args.source,args.out)
