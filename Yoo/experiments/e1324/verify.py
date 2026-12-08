"""Independently rebuild all updates and check paired metrics from saved arrays."""
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.getenv('E1324_OUT',root/'e1324'))
daily = pd.read_csv(out/'daily.csv').set_index(['date','arm'])
alerts = pd.read_csv(out/'alerts.csv').set_index(['date','arm','zone'])
stats = pd.read_csv(out/'response.csv').set_index(['fold','step'])
raw = np.load(root/'e1287/inputs.npz')
for fold in range(3):
    pack = np.load(out/f'fold{fold}.npz')
    bank,hi = joblib.load(root/f'e1322/models{fold}.joblib')
    fit = np.load(root/f'e1323/fold{fold}.npz')
    np.testing.assert_array_equal(pack['dates'],fit['dates'])
    np.testing.assert_array_equal(pack['truth'],fit['truth'])
    np.testing.assert_array_equal(pack['pred'][:2],fit['pred'][:2])
    diff = pack['pred'][0,...,4]-pack['reference'][...,4]
    for h in range(4):
        d = diff[:,:,h]
        np.testing.assert_allclose(stats.loc[(fold,h+1)],[d.size,np.count_nonzero(d),abs(d).mean(),abs(d).max()],atol=1e-12)
    for i,date in enumerate(pack['dates']):
        di=np.flatnonzero(raw['days']==date).item()
        s,q,e=[raw[k][di] for k in ('state','zone','exo')]
        t=np.arange(3,92)
        np.testing.assert_array_equal(pack['initial'][i],s[t])
        for j,name in enumerate([*pack['arms'],'reference']):
            path = pack['reference'][i] if name=='reference' else pack['pred'][j,i]
            for h in range(4):
                state = path[:,h-1] if h else s[t]
                curr = q[t-1] if name=='reference' else q[t+h]
                prev = q[t-1] if name=='reference' else q[t+h-1]
                x=np.column_stack((state,e[t+h],curr/1000,prev/1000))
                pred=np.stack([np.clip(state[:,k]+tree.predict(x),0,hi[k]) for k,tree in enumerate(bank[1])],axis=-1)
                if name in ('plus','minus','hold'):
                    sign={'plus':1,'minus':-1,'hold':0}[name]
                    pred[:,4]=np.maximum(0,s[t,4]+sign*diff[i,:,h])
                np.testing.assert_array_equal(path[:,h],pred)
                np.testing.assert_array_equal(pack['truth'][i,:,h],s[t+h+1])
            if name=='reference': continue
            pred,truth=path[:,3],s[t+4]
            maes=[np.mean(np.abs(read(pred)-read(truth))) for read in
                  (lambda a:a[:,4],lambda a:a[:,0],lambda a:a[:,2:].max(1))]
            safe=(s[t,2:]<=2).all(1)
            for k in range(3):
                positive=truth[:,2+k]>2
                alarm=pred[:,2+k]>2
                tp,fp=sum(safe&positive&alarm),sum(safe&~positive&alarm)
                np.testing.assert_array_equal(alerts.loc[(date,name,k+1)].values,[fold,sum(safe&positive),tp,fp])
            np.testing.assert_allclose(daily.loc[(date,name)].values,[fold,*maes,tp-fp],atol=1e-12)
    print('Reconstructed all paths, outcomes and metrics for fold',fold,flush=True)
seed=np.random.default_rng(0)
starts=seed.integers(9,size=(3000,3,3))
sample=np.concatenate([9*f+(starts[:,f,j,None]+np.arange(3))%9 for f in range(3) for j in range(3)],axis=1)
for r in pd.read_csv(out/'contrasts.csv').itertuples():
    left,right=[daily.xs(arm,level='arm').sort_index()[r.metric].values for arm in ('plus',r.baseline)]
    d=left-right
    np.testing.assert_allclose([r.plus_value,r.baseline_value,r.diff,r.lo,r.hi],
                               [left.mean(),right.mean(),d.mean(),*np.percentile(d[sample].mean(1),[2.5,97.5])],atol=1e-12)
print('All 12 paired contrasts verified.')
