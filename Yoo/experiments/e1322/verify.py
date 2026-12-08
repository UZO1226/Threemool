"""Rebuild the input rows, all state predictions and date-level contrasts."""
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

base = Path('/home/jio/fcsrl_src/results')
out = Path(os.environ.get('E1322_OUT', base/'e1322'))
with np.load(base/'e1287/inputs.npz') as data:
    idx = data['days'].argsort()
    dates, obs, exo, air = [data[k][idx] for k in ('days','state','exo','zone')]
daily = pd.read_csv(out/'daily.csv').set_index(['date','arm','step'])
contrasts = pd.read_csv(out/'contrasts.csv')
alarms = pd.read_csv(out/'alarms.csv').set_index(['arm','target'])
expected = {}
counts = {}
for fold in range(3):
    z = np.load(out/f'fold{fold}.npz')
    start = 18 + 9*fold
    np.testing.assert_array_equal(z['train'],dates[1:start-2])
    np.testing.assert_array_equal(z['test'],dates[start:start+9])
    banks, hi = joblib.load(out/f'models{fold}.joblib')
    np.testing.assert_array_equal(hi,np.maximum(1,obs[1:start-2].max(axis=(0,1))*1.2))
    for j in (0,1):
        assert banks[0][j] is banks[1][j]
    for j in (2,3,4):
        for b,bank in enumerate(banks):
            np.testing.assert_array_equal(np.where(bank[j].monotonic_cst)[0],[12+j+2*b,17+j+2*b])
    pred = z['pred']
    target = z['observed']
    for i,date in enumerate(z['test']):
        day = start+i
        origin = np.arange(92)
        for h in range(4):
            np.testing.assert_array_equal(target[i,:,h],obs[day,origin+h+1])
            np.testing.assert_array_equal(pred[3,i,:,h],obs[day,origin])
            k = origin+h
            for arm in range(3):
                state = pred[arm,i,:,h-1].copy() if h else obs[day,origin].copy()
                if arm == 2:
                    state[:,2:] = obs[day,k,2:]
                x = np.column_stack([state, exo[day,k], air[day,k]/1000,
                                     air[day,np.maximum(k-1,0)]/1000])
                bank = banks[int(arm==1)]
                calc = np.minimum(hi,np.maximum(0,state + np.stack([m.predict(x) for m in bank],axis=1)))
                np.testing.assert_array_equal(pred[arm,i,:,h],calc)
        for arm, name in enumerate(z['arms']):
            for h in [0,3]:
                actual, est = target[i,:,h], pred[arm,i,:,h]
                for col, f, limit in [('nh4',lambda x: x[:,0],4),('max_do',lambda x:x[:,2:].max(1),2)]:
                    a,b = f(actual), f(est)
                    err = sum(abs(a-b))/92
                    np.testing.assert_allclose(daily.loc[(date,name,h+1),col],err,atol=1e-12)
                    if h == 3:
                        key = (name,col)
                        expected.setdefault(key,[]).append(err)
                        counts[key] = counts.get(key,0) + np.array([92,sum(a>limit),sum((a>limit)&(b>limit)),sum((a<=limit)&(b>limit))])
    print('Verified all four horizons, state updates and endpoints in fold',fold,flush=True)
for key,row in alarms.iterrows():
    np.testing.assert_array_equal(row.to_numpy(),counts[key])
rng = np.random.default_rng(0)
origins = rng.integers(9,size=(3000,3,3))
sample = np.concatenate([9*f+(origins[:,f,j,None]+np.arange(3))%9 for f in range(3) for j in range(3)],axis=1)
for row in contrasts.itertuples():
    lhs,rhs = [np.array(expected[name,row.target]) for name in (row.arm,row.baseline)]
    d = lhs-rhs
    np.testing.assert_allclose([row.mae,row.baseline_mae,row.diff,row.lo,row.hi,row.days_better],
                               [lhs.mean(),rhs.mean(),d.mean(),*np.percentile(d[sample].mean(1),[2.5,97.5]),sum(d<0)],atol=1e-12)
print('All conditional forecasts, daily losses, threshold counts and six intervals verified.')
