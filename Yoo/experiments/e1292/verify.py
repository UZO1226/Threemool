"""Independently rebuild each origin, fit normal equations and verify all outputs."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.getenv('E1292_OUT',root/'e1292'))
with np.load(root/'e1287/inputs.npz') as z:
    order = np.argsort(z['days'])
    days,water,air = (z[k][order] for k in ('days','state','zone'))
with np.load(out/'predictions.npz') as z:
    pred,y,current,arms = z['pred'],z['actual'],z['now'],list(z['arms'])
    np.testing.assert_array_equal(z['days'],days[18:])
xs,ds,levels,targets,slopes = [],[],[],[],[]
for w,q in zip(water,air):
    totals = q.sum(axis=1)
    p = q/totals[:,None]
    both = np.column_stack((w[:,0],np.max(w[:,2:],axis=1)))
    for t in range(4,95):
        xs.append([*np.diff(w[t-4:t+1],axis=0)[::-1].ravel(),np.diff(np.log1p(totals[t-2:t]))[0]])
        ds.append(p[t-1]-p[t-2])
        levels.append(both[t])
        targets.append(both[t+1])
        slopes.append(both[t]-both[t-1])
x,d,levels,targets,slopes = map(np.asarray,(xs,ds,levels,targets,slopes))
for k in range(3):
    start = 18+9*k
    tr,te = slice(91,(start-2)*91),slice(start*91,(start+9)*91)
    block = slice(k*9,k*9+9)
    base = x/np.maximum(np.linalg.norm(x[tr],axis=0)/np.sqrt(len(x[tr])),1e-8)
    spread = max(np.linalg.norm(d[tr])/np.sqrt(d[tr].size),1e-8)
    for i,aug in enumerate([None,d,np.array([sorted(row) for row in d])]):
        u = base if aug is None else np.column_stack((base,aug/spread))
        a = u[tr]
        weights = np.linalg.solve(a.T@a+np.eye(a.shape[1]), a.T@(targets[tr]-levels[tr]))
        np.testing.assert_allclose((levels[te]+u[te]@weights).reshape(9,91,2),pred[i,block],atol=1e-9)
    for raw,arr in [(targets,y),(levels,current),(levels,pred[3]),(levels+slopes,pred[4])]:
        np.testing.assert_allclose(raw[te].reshape(9,91,2),arr[block])
metrics = ['nh4','max_do']
errors = (pred-y)
daily = pd.read_csv(out/'daily.csv')
for r in daily.itertuples():
    i = list(days[18:]).index(r.day)
    e = errors[arms.index(r.arm),i,:,metrics.index(r.target)]
    np.testing.assert_allclose([e.mean(),abs(e).mean()],[r.bias,r.mae],atol=1e-12)
    assert r.fold==i//9
rng = np.random.default_rng(0)
idx = np.array([[f*9+(s+j)%9 for f in range(3) for s in rng.integers(9,size=3) for j in range(3)] for _ in range(3000)])
contrasts = pd.read_csv(out/'contrasts.csv')
for r in contrasts.itertuples():
    j = metrics.index(r.target)
    delta = (abs(errors[1,...,j])-abs(errors[arms.index(r.reference),...,j])).mean(1)
    lo,hi = np.percentile(delta[idx].mean(1),[2.5,97.5])
    np.testing.assert_allclose([delta.mean(),lo,hi],[r.difference,r.lo,r.hi],atol=1e-12)
    assert (hi<0)==r.below_zero
alarms = pd.read_csv(out/'alarms.csv')
for r in alarms.itertuples():
    j = metrics.index(r.target)
    cut = [4,2][j]
    subset = (current[...,j]<=cut) if r.domain!='all' else np.ones(current.shape[:2],bool)
    positive = y[...,j]>cut
    declared = pred[arms.index(r.arm),...,j]>cut
    assert [subset.sum(),(subset&positive).sum(),(subset&positive&declared).sum(),(subset&~positive&declared).sum()]==[r.n,r.positive,r.tp,r.fp]
assert (len(daily),len(alarms),len(contrasts))==(270,20,6)
print('Verified 2457 origins, all predictions and targets, 270 date scores, 6 contrasts and 20 alarm rows.')
