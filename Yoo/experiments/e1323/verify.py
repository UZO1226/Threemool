"""Check saved paths with normal equations and date-wise transition reconstruction."""
from pathlib import Path
import os

import joblib
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.environ.get('E1323_OUT', root/'e1323'))
z = np.load(root/'e1287/inputs.npz')
dates = z['days']
daily = pd.read_csv(out/'daily.csv').set_index(['date','arm','step'])
alarms = pd.read_csv(out/'alarms.csv').set_index(['arm','target'])
caps = pd.read_csv(out/'caps.csv').set_index('fold')
counts = {}
for fold in range(3):
    f = np.load(out/f'fold{fold}.npz')
    start = 18 + 9*fold
    assert np.array_equal(sorted(dates)[1:start-2],f['train'])
    assert np.array_equal(sorted(dates)[start:start+9],f['dates'])
    train = z['state'][np.isin(dates,f['train']),:,4]
    row = np.array([s[t-3:t+5] for s in train for t in range(3,92)])
    params = []
    for label in ('centered','level'):
        x = row[:,:3] - row[:,3:4]
        if label == 'level':
            x = np.column_stack((x,row[:,3]))
        y = row[:,4:] - row[:,3:4]
        u = x-x.mean(0)
        slope = np.linalg.solve(u.T@u + np.eye(u.shape[1]),u.T@(y-y.mean(0)))
        offset = y.mean(0)-x.mean(0)@slope
        np.testing.assert_allclose(f[label+'_coef'],slope.T,atol=1e-12)
        np.testing.assert_allclose(f[label+'_intercept'],offset,atol=1e-12)
        params.append((slope,offset))
    banks,hi = joblib.load(root/f'e1322/models{fold}.joblib')
    capcount = np.zeros(2,int)
    for i,date in enumerate(f['dates']):
        idx = np.flatnonzero(dates==date).item()
        s, e, q = [z[k][idx] for k in ('state','exo','zone')]
        t = np.arange(3,92)
        truth = np.stack([s[t+h] for h in range(1,5)],axis=1)
        np.testing.assert_array_equal(f['truth'][i],truth)
        for a,arm in enumerate(f['arms']):
            path = f['pred'][a,i]
            if arm in ('centered','level'):
                v = np.stack([s[t-k,4]-s[t,4] for k in (3,2,1)],axis=1)
                if arm == 'level': v = np.column_stack((v,s[t,4]))
                slope,offset = params[int(arm=='level')]
                reconstructed = np.maximum(0,s[t,4:5]+v@slope+offset)
                np.testing.assert_allclose(path[:,:,4],reconstructed,atol=1e-12,rtol=0)
                if arm == 'centered':
                    capcount += [(s[t,4]>hi[4]).sum(),(reconstructed>hi[4]).sum()]
            if arm=='hold_do3':
                np.testing.assert_array_equal(path[:,:,4],np.repeat(s[t,4:5],4,axis=1))
            for h in range(4):
                if arm == 'persistence':
                    np.testing.assert_array_equal(path[:,h],s[t])
                    continue
                water = path[:,h-1] if h else s[t]
                x = np.column_stack((water,e[t+h],q[t+h]/1000,q[t+h-1]/1000))
                for j in range(5 if arm=='mapped' else 4):
                    prediction = np.clip(water[:,j]+banks[1][j].predict(x),0,hi[j])
                    np.testing.assert_array_equal(path[:,h,j],prediction)
            for target,read,limit in [('nh4',lambda v:v[...,0],4),('max_do',lambda v:v[...,2:].max(-1),2)]:
                for h in (0,3):
                    mae = np.mean(abs(read(path[:,h])-read(truth[:,h])))
                    np.testing.assert_allclose(daily.loc[(date,arm,h+1),target],mae,atol=1e-12)
                safe, actual, est = read(s[t])<=limit,read(truth[:,3])>limit,read(path[:,3])>limit
                key = (arm,target)
                counts[key] = counts.get(key,0)+np.array([sum(safe&actual),sum(safe&actual&est),sum(safe&~actual&est)])
    np.testing.assert_array_equal(caps.loc[fold,['origins_above','forecasts_above']].to_numpy(),capcount)
    print('Verified normal equations, all five paths and original outcomes in fold',fold,flush=True)
for key,n in counts.items():
    np.testing.assert_array_equal(alarms.loc[key].to_numpy(),n)
starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
sample = np.concatenate([9*k+(starts[:,k,j,None]+np.arange(3))%9 for k in range(3) for j in range(3)],axis=1)
for row in pd.read_csv(out/'contrasts.csv').itertuples():
    def values(arm):
        return daily.xs((arm,4),level=('arm','step')).sort_index()[row.target].values
    a,b = values('centered'),values(row.baseline)
    diff = a-b
    np.testing.assert_allclose([row.centered_mae,row.baseline_mae,row.diff,row.lo,row.hi,row.days_better],
                               [a.mean(),b.mean(),diff.mean(),*np.percentile(diff[sample].mean(1),[2.5,97.5]),sum(diff<0)],atol=1e-12)
print('All cap counts, alarms and eight paired contrasts verified.')
