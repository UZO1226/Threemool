"""Independent replay and explicit marginal differences in both update orders."""
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.getenv('E1337_OUT',root/'e1337'))
daily = pd.read_csv(out/'daily.csv').set_index(['fold','date','model','metric']).sort_index()
vol = pd.read_csv(out/'volumes.csv').set_index(['fold','arm'])
intervals = pd.read_csv(out/'intervals.csv')
assert len(daily)==108 and daily.index.is_unique and len(vol)==12 and vol.index.is_unique
assert len(intervals)==28 and not intervals.duplicated(['model','metric','term']).any()
src = np.load(root/'e1287/inputs.npz')
dates = list(src['days'])
q, states, exo = (src[k] for k in ['zone','state','exo'])
for f in range(3):
    z = np.load(out/f'fold{f}.npz')
    old = np.load(root/f'e1336/fold{f}.npz')
    u, paths = old['u'], z['paths']
    d = np.array([dates.index(day) for day in old['days']])
    np.testing.assert_array_equal(z['u'],u)
    np.testing.assert_array_equal(z['dates'],old['days'][::21])
    np.testing.assert_array_equal(paths[[0,3]],old['paths'][[0,3]])
    bank,upper = joblib.load(root/f'e1322/models{f}.joblib')
    train = q[np.argsort(dates)[1:16+9*f]]
    for j, name in enumerate(['hold','total_only','share_only','logged']):
        prev = q[d,u]
        state = [states[d,u+1]]*2
        outside = np.zeros(len(d),bool)
        for h in range(4):
            held = q[d,u]
            logged = q[d,u+h+1]
            total = (logged if j in (1,3) else held).sum(1)
            source = logged if j in (2,3) else held
            share = np.array([s/s.sum() if s.sum()>0 else np.full(5,.2) for s in source])
            air = [held,total[:,None]*share,total[:,None]*share,logged][j]
            np.testing.assert_allclose(air,z['air'][j,:,h],rtol=0,atol=1e-12)
            np.testing.assert_allclose(air.sum(1),total)
            outside |= ((air<train.min((0,1)))|(air>train.max((0,1)))).any(1)
            for m in range(2):
                x = np.column_stack((state[m],exo[d,u+h+1],air/1000,prev/1000))
                state[m] = np.clip(state[m]+np.array([reg.predict(x) for reg in bank[1]]).T,0,upper)
                if m:
                    state[m][:,4] = np.maximum(0,states[d,u+1,4]+(state[0][:,4]-paths[0,0,:,h,4]))
                np.testing.assert_array_equal(state[m],paths[j,m,:,h])
            prev = air
        v = vol.loc[f,name]
        assert v.outside_windows == outside.sum()
        assert v.zero_prior == (q[d,u].sum(1)==0).sum()
        assert v.zero_logged == (old['air'][3].sum(-1)==0).sum()
        np.testing.assert_allclose(v.mean_volume,z['air'][j].sum()/len(d)/4)
    for i,date in enumerate(z['dates']):
        for m,model in enumerate(['tree','anchored']):
            path = paths[:,m,i*21:(i+1)*21]
            for metric,flag in [('nh4',path[...,0]>4),('do',(path[...,2:]>2).any(-1))]:
                a,b,c,l = flag.sum((1,2))*15/21
                row = daily.loc[f,date,model,metric]
                np.testing.assert_allclose(row[['hold','total_only','share_only','logged']], [a,b,c,l])
                t=(b-a+l-c)/2
                s=(c-a+l-b)/2
                np.testing.assert_allclose(row[['total','share','share_minus_total','interaction','total_alone','share_alone','logged_minus_hold']],
                                           [t,s,s-t,l-b-c+a,b-a,c-a,l-a],atol=1e-12)
rng = np.random.default_rng(0)
start = rng.integers(9,size=(3000,3,3))
for r in intervals.itertuples():
    data = daily.xs((r.model,r.metric),level=('model','metric'))[r.term].values.reshape(3,9)
    sampled = sum(data[f,(start[:,f]+h)%9].sum(1) for f in range(3) for h in range(3))/27
    np.testing.assert_allclose([r.mean,r.lo,r.hi],[data.mean(),*np.percentile(sampled,[2.5,97.5])],atol=1e-12)
print('Verified four paths and both update orders across 567 windows, 108 day rows and 28 intervals.')
print(vol.groupby('arm').agg({'mean_volume':'mean','outside_windows':'sum','zero_prior':'sum','zero_logged':'sum'}))
print(daily.groupby(['model','metric'])[['hold','total_only','share_only','logged']].mean())
