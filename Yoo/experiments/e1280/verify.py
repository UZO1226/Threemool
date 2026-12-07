"""Check votes and factorial contrasts independently from the stored trajectories."""
from pathlib import Path
import os
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.environ.get('E1280_OUT',root/'e1280'))
daily=pd.read_csv(out/'daily.csv').set_index(['world','date','endpoint','arm'])
effects=pd.read_csv(out/'effects.csv').set_index(['world','half','endpoint','contrast'])
with np.load(root/'e1260/locked.npz') as z:
    blocks=z['blocks'][23:]
for w in ('v11','past148'):
    with np.load(out/f'{w}.npz') as z:
        x,paths,dates=z['truth'],z['paths'],z['days']
    for k,endpoint in enumerate(['NH4','DO']):
        def event(v):
            return v[...,0]>4 if k==0 else (v[...,2:]>2).any(axis=-1)
        errors=[]
        for i,d in enumerate(dates):
            label=event(x[i,1:])
            hold=np.repeat(event(x[i,::12]),12)[:95]
            b=[]
            for j,arm in enumerate('FNOBH'):
                votes=hold.astype(float) if j==4 else np.count_nonzero(event(paths[j,i]),axis=0)/5
                residual=votes-label
                vals=[np.dot(residual,residual)/95,15*sum(label),15*sum(votes),
                      15*abs(sum(votes)-sum(label))]
                np.testing.assert_allclose(daily.loc[(w,d,endpoint,arm),['brier','observed_min','predicted_min','absolute_min_error']].to_numpy(dtype=float),vals,atol=1e-10)
                b.append(vals[0])
            errors.append(b)
        for half,sl in [('first',slice(0,45)),('second',slice(45,None))]:
            f,n,o,b,h=np.array(errors)[sl].T
            group=blocks[sl]
            rng=np.random.default_rng(0)
            freq=np.zeros((3000,45))
            for key in np.unique(group):
                ix=np.where(group==key)[0]
                sampled=rng.choice(ix,size=(3000,len(ix)))
                np.add.at(freq,(np.arange(3000)[:,None],sampled),1)
            for name,v in [('B-F',b-f),('B-H',b-h),('own_minus_other',(o-n)*(1 if k==0 else -1)),
                           ('interaction',b-n-o+f),('N_gain',(f-n+o-b)/2),('O_gain',(f-o+n-b)/2)]:
                np.testing.assert_allclose(effects.loc[w,half,endpoint,name], [v.mean(),*np.quantile(freq@v/45,[.025,.975])],atol=1e-12)
    print(w,'all daily votes, exposure minutes and 24 factorial contrasts and intervals verified')
