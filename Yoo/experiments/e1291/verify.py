"""Rebuild predictions from raw rows and solve ridge by the normal equations."""
from pathlib import Path
import os
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.getenv('E1291_OUT',root/'e1291'))
with np.load(root/'e1287/inputs.npz') as z:
    ordering = sorted(range(45),key=lambda i:z['days'][i])
    days, water, flows = (z[key][ordering] for key in ('days','state','zone'))
with np.load(out/'predictions.npz') as z:
    pred, actual, arms = z['pred'],z['actual'],list(z['arms'])
    np.testing.assert_array_equal(days[18:],z['days'])
    np.testing.assert_array_equal(z['fold'],np.repeat(np.arange(3),9))
total = flows.sum(2)
shares = flows[:,:,1:]/total[:,:,None]
x,y,start,trend = [],[],[],[]
for d in range(1,45):
    for t in range(2,95):
        v = water[d,t]
        angle = 2*np.pi*t/96
        base = [*v,*(v-water[d,t-1]),np.log1p(total[d,t-1]),np.log1p(total[d,t-2]),
                *shares[d,t-2],np.sin(angle),np.cos(angle)]
        x.append((base,shares[d,t-1]-shares[d,t-2],shares[d-1,t-1]-shares[d-1,t-2]))
        def target(time):
            row = water[d,time]
            return np.array([row[0],max(row[2:])])
        y.append(target(t+1)-target(t))
        start.append(target(t))
        trend.append(target(t)-target(t-1))
base,new,placebo = map(np.array,zip(*x))
start, y, trend = map(np.array,(start,y,trend))
for k in range(3):
    ix = 18+9*k
    tr = slice(0,(ix-3)*93)
    te = slice((ix-1)*93,(ix+8)*93)
    for a,design in enumerate((base,np.column_stack([base,new]),np.column_stack([base,placebo]))):
        m = design[tr].mean(0)
        sd = design[tr].std(0)
        sd[sd==0] = 1
        u = (design[tr]-m)/sd
        bias = y[tr].mean(0)
        w = np.linalg.solve(u.T@u+np.eye(u.shape[1]),u.T@(y[tr]-bias))
        forecast = start[te]+bias+(design[te]-m)/sd@w
        np.testing.assert_allclose(forecast.reshape(9,93,2),pred[a,9*k:9*k+9],rtol=1e-8,atol=1e-9)
    for expected,arr in [(start[te]+y[te],actual),(start[te],pred[3]),(start[te]+trend[te],pred[4])]:
        np.testing.assert_allclose(expected.reshape(9,93,2),arr[9*k:9*k+9])
daily = pd.read_csv(out/'daily.csv')
errors = np.abs(pred-actual).mean(2)
for i,a in enumerate(arms):
    part = daily[daily.arm==a]
    np.testing.assert_array_equal(part.day,days[18:])
    np.testing.assert_allclose(part[['nh4','max_do']],errors[i])
rng = np.random.default_rng(0)
indices = []
for _ in range(3000):
    picks = []
    for block in range(3):
        for first in rng.integers(9,size=3):
            picks.extend(block*9+(first+j)%9 for j in (0,1,2))
    indices.append(picks)
table = pd.read_csv(out/'contrasts.csv')
for row in table.itertuples():
    metric = ('nh4','max_do').index(row.target)
    delta = errors[1,:,metric]-errors[arms.index(row.reference),:,metric]
    lo,hi = np.percentile(delta[indices].mean(1),[2.5,97.5])
    np.testing.assert_allclose([delta.mean(),lo,hi],[row.delta,row.lo,row.hi],atol=1e-12)
    assert bool(row.passed)==bool(hi<0)
print('Five arms, 27 dates, 93 origins, two targets, 135 daily rows and four bootstrap intervals verified.')
print(daily.groupby(['fold','arm'])[['nh4','max_do']].mean().round(4).to_string())
