"""Verify round results from member trajectories and bootstrap day multiplicities."""
import numpy as np
import pandas as pd
from score import out

rows=pd.read_csv(out/'daily.csv').set_index(['world','alpha','arm','date'])
effects=pd.read_csv(out/'effects.csv').set_index(['world','alpha'])
for world in ('v11','past148'):
    with np.load(out/f'{world}.npz') as z:
        x,flow=z['states'],z['flow']
        assert x.shape==(3,2,45,5,95,5) and np.isfinite(x).all() and x.min()>=0
        assert flow.shape==x.shape[:-1]
        dates,blocks=z['days'],z['blocks']
        rng=np.random.default_rng(0)
        draws=np.column_stack([rng.choice(g,(3000,len(g))) for b in np.unique(blocks)
                               for g in [np.flatnonzero(blocks==b)]])
        weights=np.array([np.bincount(v,minlength=len(dates)) for v in draws])/len(dates)
        for i,alpha in enumerate(z['scales']):
            values=[]
            for j,arm in enumerate(('A','cross')):
                day_values=[]
                for d,date in enumerate(dates):
                    state=x[i,j,d]
                    metrics=[flow[i,j,d].sum()/20,(state[...,0]>4).sum()*3,
                             (state[...,2:]>2).any(axis=-1).sum()*3]
                    np.testing.assert_allclose(rows.loc[world,alpha,arm,date],metrics,atol=1e-9)
                    day_values.append(metrics)
                values.append(np.asarray(day_values))
            ref,active=values
            e=effects.loc[world,alpha]
            for j,k in enumerate(('air_pct','nh_min','do_min')):
                left,right=active[:,j],ref[:,j]
                if j==0:
                    estimate=100*(left.mean()/right.mean()-1)
                    samples=100*((weights@left)/(weights@right)-1)
                else:
                    estimate=(left-right).mean()
                    samples=weights@(left-right)
                np.testing.assert_allclose([e[k],e[k+'_low'],e[k+'_high']],
                        [estimate,*np.quantile(samples,[.025,.975])],atol=1e-10)
print('540 daily rows and all 18 component contrasts with 95% intervals reconstructed.')
