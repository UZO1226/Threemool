"""Rebuild every forecast with centered ridge normal equations and verify paired summaries."""
from pathlib import Path
import os

import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.getenv('E1329_OUT',root/'e1329'))
raw = np.load(root/'e1287/inputs.npz')
dates,s,e,q = [raw[k] for k in ('days','state','exo','zone')]
daily = pd.read_csv(out/'daily.csv').set_index(['day','metric','measure','model'])
summary = pd.read_csv(out/'summary.csv').set_index(['metric','reference'])
for f in range(3):
    z = np.load(out/f'fold{f}.npz')
    frozen = np.load(root/f'e1328/fold{f}.npz')
    train = np.sort(dates)[1:16+9*f]
    np.testing.assert_array_equal(train,z['train'])
    np.testing.assert_array_equal(frozen['days'],z['days'])
    np.testing.assert_array_equal(frozen['t'],z['t'])
    pairs = [(np.flatnonzero(dates==d).item(),t) for d in train for t in range(3,92)]
    tests = [(np.flatnonzero(dates==d).item(),t) for d,t in zip(z['days'],z['t'])]
    def design(pairs,h,use_order,schedule=None):
        result = []
        for i,(d,t) in enumerate(pairs):
            flow = q[d,t:t+4].sum(1)
            if schedule is not None:
                flow = flow[schedule[i]]
            segment = flow[:h]
            extra = segment[:-1]-np.mean(segment) if use_order else []
            result.append(np.r_[s[d,t],s[d,t]-s[d,t-1],s[d,t-1]-s[d,t-2],e[d,t],q[d,t-1],np.mean(segment),extra])
        return np.asarray(result)
    for h in range(1,5):
        y = np.array([s[d,t+h]-s[d,t] for d,t in pairs])
        current = np.array([s[d,t] for d,t in tests])
        np.testing.assert_array_equal(np.array([s[d,t+h] for d,t in tests]),z['truth'][:,h-1])
        for m in (0,1):
            x = design(pairs,h,m==0)
            mu,sd = x.mean(0),x.std(0)
            sd[x.max(0)==x.min(0)] = 1
            x = (x-mu)/sd
            center = x.mean(0)
            x -= center
            beta = np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@(y-y.mean(0)))
            for c,sequence in enumerate((None,frozen['orders'][frozen['joint']])):
                xt = design(tests,h,m==0,sequence)
                estimate = np.maximum(0, current+((xt-mu)/sd-center)@beta+y.mean(0))
                np.testing.assert_allclose(z['pred'][m,c,:,h-1],estimate,rtol=0,atol=1e-9)
                np.testing.assert_array_equal(z['pred'][2,c,:,h-1],current)
    for day in np.unique(z['days']):
        rows = np.flatnonzero(z['days']==day)
        for k,metric,limit in [(0,'nh4',4),(1,'max_do',2)]:
            def project(a):
                return a[...,0] if k==0 else a[...,2:].max(-1)
            truth = project(z['truth'][rows])
            for m,name in enumerate(['ordered','mean','persistence']):
                for c,scenario in enumerate(['identity','selected']):
                    pred = project(z['pred'][m,c,rows])
                    value = 15*np.count_nonzero(pred>limit)/len(rows)
                    np.testing.assert_allclose(daily.loc[day,metric,scenario,name],[f,value],atol=1e-12)
                    if c==0:
                        np.testing.assert_allclose(daily.loc[day,metric,'mae',name],[f,np.abs(pred-truth).mean()],atol=1e-12)
    print('Verified raw inputs, normal-equation fits, both paths and daily scores in fold',f)
blocks = np.random.default_rng(0).integers(9,size=(3000,3,3))
idx = np.concatenate([9*f+(blocks[:,f,j,None]+np.arange(3))%9 for f in range(3) for j in range(3)],axis=1)
for metric,ref in summary.index:
    def get(measure,model):
        return daily.xs((metric,measure,model),level=('metric','measure','model')).sort_index().value.values
    v = (get('selected','ordered')-get('identity','ordered') if ref=='identity' else get('mae','ordered')-get('mae',ref))
    np.testing.assert_allclose(summary.loc[metric,ref],[v.mean(),*np.percentile(v[idx].mean(1),[2.5,97.5])],atol=1e-12)
print('Verified all six intervals')
