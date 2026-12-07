"""Rebuild primary comparisons from trajectory integrals and bootstrap date multiplicities."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.environ.get('E1279_OUT',root/'e1279'))
effects=pd.read_csv(out/'effects.csv').set_index(['world','policy','reference'])
daily=pd.read_csv(out/'daily.csv').set_index(['world','arm','date'])
with np.load(root/'e1260/locked.npz') as z:
    dates=z['days'][68:]
    block=z['blocks'][68:]
freq=np.zeros((3000,len(dates)),int)
rng=np.random.default_rng(0)
for b in np.unique(block):
    permitted=np.where(block==b)[0]
    chosen=rng.choice(permitted,(3000,len(permitted)))
    np.add.at(freq,(np.arange(3000)[:,None],chosen),1)
for w in ('v11','past148'):
    values={}
    for arm in ('v11','past148','always_S','M','A','P'):
        if arm=='P':
            file=root/'e1275'/f'{w}_reachable.npz'
        elif arm in ('M','A'):
            label='full5' if arm=='A' else 'full5_M'
            file=root/'e1274'/f'{w}_{label}_track.npz'
        else:
            file=out/f'{w}_{arm}.npz'
        with np.load(file) as z:
            tr=z['trace'][-225:]
        date_sums=[]
        for i,d in enumerate(dates):
            five=tr[5*i:5*i+5]
            vals=np.array([five[:,:,0].sum()/20,3*np.count_nonzero(five[:,:,1]>4),
                           3*np.count_nonzero(five[:,:,2]>2)])
            np.testing.assert_allclose(daily.loc[w,arm,d],vals,rtol=1e-12)
            date_sums.append(vals)
        values[arm]=np.array(date_sums)
    for (world,arm,baseline),line in effects.iterrows():
        if world!=w:
            continue
        for weights,cols in [(np.ones((1,len(dates))),['']), (freq,['_low','_high'])]:
            v=weights@values[arm]
            u=weights@values[baseline]
            diff=(v-u)/weights.sum(1)[:,None]
            diff[:,0]=100*(v[:,0]-u[:,0])/u[:,0]
            result=diff if len(cols)==1 else np.quantile(diff,[.025,.975],axis=0)
            for suffix,row in zip(cols,result):
                np.testing.assert_allclose(row,[line[k+suffix] for k in ('air_pct','nh_min','do_min')],atol=1e-9)
    print(w,'six daily traces and every effect and pointwise interval match')
