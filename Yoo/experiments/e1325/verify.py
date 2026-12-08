"""Reconstruct allocation, transitions, date means and resampling from frozen inputs."""
from pathlib import Path
import os
import joblib
import numpy as np
import pandas as pd

base = Path('/home/jio/fcsrl_src/results')
out = Path(os.getenv('E1325_OUT',base/'e1325'))
raw=np.load(base/'e1287/inputs.npz')
daily=pd.read_csv(out/'daily.csv').set_index(['date','command','evaluator'])
magnitudes=pd.read_csv(out/'magnitude.csv').set_index(['date','command','baseline'])
for f in range(3):
    z=np.load(out/f'fold{f}.npz')
    old=np.load(base/f'e1324/fold{f}.npz')
    banks,hi=joblib.load(base/f'e1322/models{f}.joblib')
    paths=z['paths']; air=z['air']; ref=old['reference']
    np.testing.assert_array_equal(paths[0],old['pred'][[0,2]])
    for i,date in enumerate(z['dates']):
        day=np.flatnonzero(raw['days']==date).item()
        s,e,q=[raw[k][day] for k in ('state','exo','zone')]
        t=np.arange(3,92)
        r=sum(raw['ratio'][day])/5
        np.testing.assert_allclose(z['ratio'][i],r)
        for h in range(4):
            logged=q[t+h]
            for c in range(3):
                rate=air[c,i,:,h]
                if c==0: np.testing.assert_array_equal(rate,logged)
                if c==1: np.testing.assert_allclose(rate,logged*r,atol=1e-10,rtol=0)
                if c==2:
                    budget=logged.sum(1)*r
                    np.testing.assert_allclose(rate.sum(1),budget,atol=1e-9,rtol=0)
                    np.testing.assert_allclose(rate[:,4],np.minimum(logged[:,4],budget),atol=1e-9,rtol=0)
                    # Equality of proportions, including rows with zero front flow.
                    np.testing.assert_allclose(rate[:,:4]*logged[:,:4].sum(1)[:,None],
                                               logged[:,:4]*rate[:,:4].sum(1)[:,None],atol=1e-8,rtol=1e-13)
                previous=air[c,i,:,h-1] if h else q[t-1]
                for j in range(2):
                    state=paths[c,j,i,:,h-1] if h else s[t]
                    x=np.column_stack((state,e[t+h],rate/1000,previous/1000))
                    calc=np.stack([np.clip(state[:,k]+m.predict(x),0,hi[k]) for k,m in enumerate(banks[1])],axis=1)
                    if j:
                        calc[:,4]=np.maximum(0,s[t,4]+(paths[c,0,i,:,h,4]-ref[i,:,h,4]))
                    np.testing.assert_array_equal(paths[c,j,i,:,h],calc)
        for c,cmd in enumerate(z['commands']):
            for j,ev in enumerate(z['evaluators']):
                v=paths[c,j,i]
                np.testing.assert_allclose(daily.loc[date,cmd,ev].to_numpy(),[f,air[c,i].sum()/356,
                    (v[...,0]>4).sum()*15/89,(v[...,2:].max(-1)>2).sum()*15/89],atol=1e-10,rtol=0)
        for c,b in ((1,0),(2,0),(2,1)):
            delta=paths[c,0,i,:,3,4]-paths[b,0,i,:,3,4]
            a=np.abs(delta)
            np.testing.assert_allclose(magnitudes.loc[date,z['commands'][c],z['commands'][b]].to_numpy(),
                [f,sum(a==0),sum((a>0)&(a<=.5)),sum(a>.5),a.mean(),a.max(),sum(delta<0),sum(delta>0)],atol=1e-11)
    print('Verified fold',f,flush=True)
starts=np.random.default_rng(0).integers(9,size=(3000,3,3))
idx=np.concatenate([9*f+(starts[:,f,j,None]+np.arange(3))%9 for f in range(3) for j in range(3)],axis=1)
for row in pd.read_csv(out/'contrasts.csv').itertuples():
    def values(arm):
        return daily.xs((arm,row.evaluator),level=('command','evaluator')).sort_index()[row.metric].values
    d=values(row.command)-values(row.baseline)
    np.testing.assert_allclose([row.mean,row.lo,row.hi,row.changed_days],
                               [d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),sum(abs(d)>1e-10)],atol=1e-10)
print('All allocations, transitions, event durations and 18 paired contrasts verified.')
