"""Verify each permutation separately from raw dates and refit archives."""
from itertools import permutations
from pathlib import Path
import os

import joblib
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.getenv('E1328_OUT',root/'e1328'))
raw = np.load(root/'e1287/inputs.npz')
days = raw['days']
s,q,e = [raw[k] for k in ('state','zone','exo')]
daily = pd.read_csv(out/'daily.csv').set_index(['day','mode','scenario','metric'])
summary = pd.read_csv(out/'summary.csv').set_index(['mode','scenario','metric'])
starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
idx = np.concatenate([9*f+(starts[:,f,k,None]+np.arange(3))%9 for f in range(3) for k in range(3)],axis=1)
orders = list(permutations(range(4)))
for f in range(3):
    z = np.load(out/f'fold{f}.npz')
    base,hi = joblib.load(root/f'e1322/models{f}.joblib')
    fits = joblib.load(root/f'e1326/models{f}.joblib')
    dates = np.sort(days)[18+9*f:27+9*f]
    pairs = [(np.flatnonzero(days==day).item(),t) for day in dates for t in range(3,92,4)]
    pairs = [(d,t) for d,t in pairs if all(0<v<=9000 for v in q[d,t:t+4].sum(1))]
    d,t = np.array(pairs).T
    np.testing.assert_array_equal(z['days'],days[d])
    np.testing.assert_array_equal(z['t'],t)
    np.testing.assert_array_equal(z['orders'],orders)
    costs = z['costs']
    record = q[d[:,None],t[:,None]+np.arange(4)]
    total = record.sum(-1)
    for j,perm in enumerate(orders):
        applied = np.stack([record[:,k]*(total[:,p]/total[:,k])[:,None] for k,p in enumerate(perm)],axis=1)
        np.testing.assert_allclose(applied.sum((1,2)),total.sum(1),rtol=1e-13)
        for m,mode in enumerate(('full','local','cyclic')):
            st = s[d,t].copy()
            counts = np.zeros((len(d),2),int)
            for k in range(4):
                prev = applied[:,k-1] if k else q[d,t-1]
                common = np.column_stack((st,e[d,t+k]))
                x = np.column_stack((common,applied[:,k]/1000,prev/1000))
                inc = []
                for sensor,model in enumerate(base[1]):
                    if m and sensor>=2:
                        zone = ((2,3,4) if m==1 else (3,4,2))[sensor-2]
                        local = np.column_stack((common,applied[:,k,zone]/1000,prev[:,zone]/1000))
                        inc.append(fits[mode][sensor-2].predict(local))
                    else:
                        inc.append(model.predict(x))
                st = np.clip(st+np.array(inc).T,0,hi)
                counts += np.column_stack((st[:,0]>4,st[:,2:].max(1)>2))
            np.testing.assert_array_equal(costs[:,j,m],counts)
    for i,c in enumerate(costs):
        for omitted in range(4):
            use = [m for m in range(3) if m!=omitted]
            feasible = [j for j in range(24) if np.all(c[j,use]<=c[0,use])]
            best = min(feasible,key=lambda j:(c[j,use].sum(),j))
            assert best==(z['held'][i,omitted] if omitted<3 else z['joint'][i])
    for m,mode in enumerate(('full','local','cyclic')):
        for label,pick in [('held',z['held'][:,m]),('joint',z['joint'])]:
            delta = costs[np.arange(len(t)),pick,m]-costs[:,0,m]
            for day in dates:
                active = days[d]==day
                for k,metric in enumerate(('nh4','do')):
                    v = delta[active,k]
                    can = costs[active,:1,m,k]-costs[active,:,m,k]
                    strict = (costs[active,:,:,:]<costs[active,:1,:,:]).all((2,3)).any(1)
                    np.testing.assert_allclose(daily.loc[day,mode,label,metric],
                        [f,len(v),np.sum(pick[active]!=0),np.sum(v<0),np.sum(v>0),np.sum(can.max(1)>0),sum(strict),15*v.mean()],atol=1e-12)
    print('Verified fold',f, 'including every candidate cost and selected index')
for key,tab in daily.reset_index().groupby(['mode','scenario','metric']):
    v = tab.sort_values('day').minutes.values
    np.testing.assert_allclose(summary.loc[key],[*tab[['windows','changed','better','worse','possible','all_strict']].sum(),
                               v.mean(),*np.percentile(v[idx].mean(1),[2.5,97.5])],atol=1e-12)
print('All date estimates, 12 paired intervals and stage counts verified')
