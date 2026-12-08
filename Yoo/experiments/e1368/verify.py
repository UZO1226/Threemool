"""Rebuild the local tree and both calibration slopes before checking the masks."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

base=Path('/home/jio/fcsrl_src/results')
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=base/'e1368')
out=parser.parse_args().out
raw=np.load(base/'e1287/inputs.npz')
order=raw['days'].argsort()
dates,s,e,q=(raw[k][order] for k in ('days','state','exo','zone'))
daily=pd.read_csv(out/'daily.csv').set_index(['fold','date'])
activity=pd.read_csv(out/'activity.csv').set_index('fold')
report=pd.read_csv(out/'intervals.csv').set_index('measure')
methods=['P','C','G','J','LL']
assert len(daily)==27 and len(activity)==3 and len(report)==12
all_errors=[]
for f in range(3):
    z=np.load(out/f'fold{f}.npz')
    tree=joblib.load(base/f'e1326/models{f}.joblib')['local'][2]
    _,cap=joblib.load(base/f'e1322/models{f}.joblib')
    subset=np.arange(16+9*f,27+9*f)
    np.testing.assert_equal(dates[subset],z['dates'])
    p=s[subset,8:92,4]; truth=s[subset,9:93,4]
    flow=q[subset,8:92,4]-q[subset,7:91,4]
    increments=[]
    for d in subset:
        def estimate(t,cmd):
            inputs=np.c_[s[d,t],e[d,t],cmd/1000,q[d,t-1,4]/1000]
            return s[d,t,4]+tree.predict(inputs)
        h=np.arange(4,91)
        residual=s[d,h+1,4]-np.clip(estimate(h,q[d,h,4]),0,cap[4])
        bias=np.array([np.mean(residual[k:k+4]) for k in range(84)])
        t=np.arange(8,92)
        a,b=(np.clip(estimate(t,cmd)+bias,0,cap[4]) for cmd in (q[d,t,4],q[d,t-1,4]))
        increments.append(a-b)
    increments=np.asarray(increments)
    co=[]
    for j,x in enumerate((flow[:2],increments[:2])):
        y=(truth-p)[:2]
        nz=x!=0
        points=y[nz]/x[nz] if nz.any() else np.array([0.])
        if j==1:
            points=np.clip(np.r_[0,1,points],0,1)
        points=np.unique(points)
        loss=np.abs(y.ravel()[None,:]-points[:,None]*x.ravel()).sum(1)
        co.append(points[loss.argmin()])
    ll=p+co[1]*increments
    c=p+co[0]*flow
    active=ll!=p
    u=np.abs(flow[:2].ravel())
    target=np.count_nonzero(active[:2])
    if target in (0,u.size):
        cut=np.inf if target==0 else -np.inf
    else:
        cuts=np.r_[-np.inf,np.unique(u)]
        cut=min(cuts,key=lambda value:(abs(np.count_nonzero(u>value)-target),np.count_nonzero(u>value)))
    g=np.abs(flow)>cut
    np.testing.assert_equal(z['cut'],cut)
    np.testing.assert_equal(z['target_count'],target)
    np.testing.assert_equal(z['large'],g)
    np.testing.assert_equal(z['changed'],active)
    cg,ca=g[2:],active[2:]
    np.testing.assert_allclose(activity.loc[f],[cut,target,g[:2].sum(),cg.sum(),ca.sum(),(cg&ca).sum(),(cg|ca).sum()],atol=1e-12)
    pred=np.array([p,c,np.where(g,c,p),np.where(active,c,p),ll])[:,2:]
    np.testing.assert_allclose(pred,z['pred'],atol=1e-12,rtol=0)
    np.testing.assert_equal(z['truth'],truth[2:])
    errors=np.abs(pred-truth[2:])
    for j,d in enumerate(subset[2:]):
        np.testing.assert_allclose(daily.loc[f,dates[d]],errors[:,j].mean(1),atol=1e-12)
    all_errors.append(errors)
errors=np.concatenate(all_errors,axis=1)
starts=np.random.default_rng(0).integers(9,size=(3000,3,3))
ix=np.array([[9*f+(v+k)%9 for f,blocks in enumerate(draw) for v in blocks for k in range(3)] for draw in starts])
for name,row in report.iterrows():
    names=name.split('-')
    values=errors[methods.index(names[0])].copy()
    if len(names)>1:
        values-=errors[methods.index(names[1])]
    day=values.mean(1)
    np.testing.assert_allclose(row,[day.mean(),*np.percentile(day[ix].mean(1),[2.5,97.5])],atol=1e-12)
print('Verified 3 thresholds, 6 slopes, per-origin masks and predictions, 27 days, activity counts and 12 intervals.')
