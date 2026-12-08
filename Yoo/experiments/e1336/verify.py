"""Rebuild flows, transitions, day averages and block intervals from frozen inputs."""
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.getenv('E1336_OUT', root/'e1336'))
src = np.load(root/'e1287/inputs.npz')
dates, flow, exo, states = (src[k] for k in ('days','zone','exo','state'))
table = pd.read_csv(out/'daily.csv').set_index(['fold','day','arm','model'])
intervals = pd.read_csv(out/'intervals.csv')
assert table.index.is_unique and len(table) == 27*8 and len(intervals) == 8
limited, moved_all, gaps = [], [], []
for fold in range(3):
    z = np.load(out/f'fold{fold}.npz')
    old = np.load(root/f'e1325/fold{fold}.npz')
    forecast = np.load(root/f'e1335/fold{fold}.npz')
    bank, upper = joblib.load(root/f'e1322/models{fold}.joblib')
    days = np.repeat(old['dates'],21)
    u = np.tile(np.arange(7,88,4),9)
    np.testing.assert_array_equal(z['days'],days)
    np.testing.assert_array_equal(z['u'],u)
    ids = np.array([list(dates).index(day) for day in days])
    before = flow[ids,u]
    observed = states[ids[:,None],u[:,None]+np.arange(2,6)]
    np.testing.assert_array_equal(observed,z['observed'])
    for i,(day,t) in enumerate(zip(days,u)):
        pos, = np.where((forecast['days']==day)&(forecast['u']==t))
        raw = forecast['mean'][pos.item()]
        direction = raw - sum(raw)/5
        lam = min([1.] + [v/abs(r) for v,r in zip(before[i],direction) if r])
        np.testing.assert_allclose(lam,z['scale'][i],atol=1e-12)
        for a, sign in enumerate([0,1,-1]):
            expected = np.tile(before[i]+sign*lam*direction,(4,1))
            np.testing.assert_allclose(z['air'][a,i],expected,atol=1e-10)
    air, paths = z['air'],z['paths']
    np.testing.assert_array_equal(air[3],flow[ids[:,None],u[:,None]+np.arange(1,5)])
    logged_paths = np.take(old['paths'][0],np.arange(8,89,4)-3,axis=2).reshape(2,189,4,5)
    np.testing.assert_allclose(paths[3],logged_paths,atol=1e-12,rtol=0)
    moved = abs(air[1]-air[0]).sum((1,2))/8
    np.testing.assert_allclose(moved,abs(air[2]-air[0]).sum((1,2))/8)
    moved_all.extend(moved)
    limited.extend(z['scale'])
    for armno,arm in enumerate(z['arms']):
        for m,model in enumerate(z['models']):
            previous_state = states[ids,u+1]
            previous_air = before
            for h in range(4):
                x = np.column_stack([previous_state,exo[ids,u+h+1],air[armno,:,h]/1000,previous_air/1000])
                step = np.column_stack([np.clip(previous_state[:,k]+reg.predict(x),0,upper[k])
                                        for k,reg in enumerate(bank[1])])
                if m:
                    step[:,4] = np.maximum(0,states[ids,u+1,4]+(paths[armno,0,:,h,4]-paths[0,0,:,h,4]))
                np.testing.assert_allclose(step,paths[armno,m,:,h],atol=1e-12,rtol=0)
                previous_state, previous_air = step, air[armno,:,h]
            for day in old['dates']:
                mask = days == day
                p = paths[armno,m,mask]
                row = table.loc[fold,day,arm,model]
                for metric,component,limit in [('nh4',slice(0,1),4),('do',slice(2,5),2)]:
                    def count(y):
                        return ((y[:,:,component]>limit).any(-1)).sum(1)*15
                    np.testing.assert_allclose(row[metric+'_minutes'],count(p).mean())
                    if arm=='logged':
                        np.testing.assert_allclose(row['logged_'+metric+'_mae'],abs(count(p)-count(observed[mask])).mean())
                np.testing.assert_allclose(row.air_nm3,air[armno,mask].sum()/21/4)
                np.testing.assert_allclose(row.half_l1_nm3,abs(air[armno,mask]-air[0,mask]).sum()/21/8)
    gaps.append(np.abs(paths[1,:,:,:,0]-paths[0,:,:,:,0]).max())
starts = np.random.default_rng(0).integers(0,9,(3000,3,3))
for row in intervals.itertuples():
    v = table.xs(row.model,level='model')[row.metric].unstack('arm')
    diff = (v.forward-v[row.baseline]).values.reshape(3,9)
    sampled = sum(diff[f,(starts[:,f]+j)%9].sum(1) for j in range(3) for f in range(3))/27
    np.testing.assert_allclose([row.difference,row.lo,row.hi],[diff.mean(),*np.percentile(sampled,[2.5,97.5])],atol=1e-12)
print('Verified 567 windows, flows, model transitions, logged replay, daily scores and eight intervals')
print('scaled / zero / total',sum(x<1 for x in limited),sum(x==0 for x in limited),len(limited))
print('mean volume transferred',np.mean(moved_all),'zero movement',sum(x==0 for x in moved_all))
print('max forward vs hold NH4 concentration difference by fold',gaps)
print(table.groupby(['arm','model']).mean().round(4).to_string())
