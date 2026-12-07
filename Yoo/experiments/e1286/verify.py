"""Independent subset weights, event labels, date aggregation and intervals."""
from math import comb
import numpy as np
import pandas as pd
from attribute import root,out
daily=pd.read_csv(out/'daily.csv').set_index(['world','day']).sort_index()
tab=pd.read_csv(out/'contrasts.csv').set_index(['world','alternative'])
for world in ('v11','past148'):
    with np.load(out/f'{world}.npz') as z:
        days,blocks,v,phi,obs=[z[k] for k in ('days','blocks','outputs','phi','observed')]
    assert v.shape==(8,45,5,95) and np.isfinite(v).all() and v.min()>=0
    with np.load(root/'e1285'/f'{world}.npz') as previous:
        p=previous['paths']
        np.testing.assert_array_equal(v[0],p[0,...,0])
        np.testing.assert_array_equal(v[-1],p[-1,...,0])
    for g in range(3):
        terms=[(v[s | 1<<g]-v[s])/(3*comb(2,s.bit_count())) for s in range(8) if not s & (1<<g)]
        np.testing.assert_allclose(phi[g],sum(terms),rtol=0,atol=1e-12)
    for i,day in enumerate(days):
        n=0
        totals=np.zeros(4)
        for m in range(5):
            below=v[-1,i,m]-obs[i] < -1e-6
            start=np.flatnonzero(np.diff(below.astype(int),prepend=0)==1)
            n+=len(start)
            totals[0]+=(obs[i,start]-v[0,i,m,start]).sum()
            totals[1:]-=phi[:,i,m][:,start].sum(1)
        np.testing.assert_allclose(daily.loc[(world,day)],np.r_[n,totals/475],atol=1e-12,rtol=0)
    rng=np.random.default_rng(0)
    groups=[np.flatnonzero(blocks==b) for b in sorted(set(blocks))]
    draws=np.column_stack([rng.choice(g,(3000,len(g))) for g in groups])
    weights=np.stack([np.bincount(ix,minlength=45) for ix in draws])/45
    for alt in ('nh4','no3'):
        scores=daily.loc[world].loc[days]
        diff=(scores['do']-scores[alt]).to_numpy()
        lo,hi=np.quantile(weights@diff,[.025,.975])
        row=tab.loc[(world,alt)]
        np.testing.assert_allclose([diff.mean(),lo,hi],row[['gap','low','high']].astype(float),atol=1e-12)
        assert bool(row['passes'])==(lo>0)
    print(world,'8 coalition endpoints/weights, all onset totals and both intervals verified')
