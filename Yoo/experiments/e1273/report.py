"""Reduce matched, closed-loop member paths to date-paired operating contrasts."""
from pathlib import Path
import os

import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.environ.get('E1273_OUT', root/'e1273'))
keys = ('air','nh4','do')
controls = ('none','full5','full5_M','linked_A')
pairs = [('full5_M','linked_A'),('full5','none'),('full5_M','full5')]


def contrast(a,b,axis):
    x,y = a.mean(axis=axis), b.mean(axis=axis)
    diff = x-y
    diff[...,0] = 100*(x[...,0]/y[...,0]-1)
    return diff


def summarize():
    with np.load(root/'e1260/locked.npz') as z:
        days, blocks = z['days'][23:],z['blocks'][23:]
    rng = np.random.default_rng(0)
    draws = np.column_stack([rng.choice(idx,(3000,len(idx))) for group in np.unique(blocks)
                             for idx in [np.flatnonzero(blocks==group)]])
    daily, effects, operations = [],[],[]
    for world in ('v11','past148'):
        values = {}
        for control in controls:
            with np.load(out/f'{world}_{control}.npz') as z:
                np.testing.assert_array_equal(z['days'],days)
                modes=z['modes']
                traces=z['trace']
            for mode,tr in zip(modes,traces):
                air,nh4,do,requested = tr.transpose(2,0,1)
                metrics = np.column_stack([air.sum(1)/4,(nh4>4).sum(1)*15,(do>2).sum(1)*15])
                m=metrics.reshape(90,5,3).mean(1)
                values[control,mode]=m
                touched=(abs(air-requested)>1e-8).reshape(90,5,95).mean((1,2))
                for day,v,rate in zip(days,m,touched):
                    daily.append(dict(world=world,mode=mode,control=control,day=day,
                                      **dict(zip(keys,v)),limited_pct=100*rate))
                operations.append(dict(world=world,mode=mode,control=control,
                                       **dict(zip(keys,m.mean(0))),limited_pct=100*touched.mean()))
        for control,baseline in pairs:
            raw_a,raw_b = values[control,'free'],values[baseline,'free']
            for mode in modes:
                a,b = values[control,mode],values[baseline,mode]
                point=contrast(a,b,0)
                boot=contrast(a[draws],b[draws],1)
                lo,hi=np.percentile(boot,[2.5,97.5],axis=0)
                for j,key in enumerate(keys):
                    effects.append(dict(world=world,mode=mode,control=control,baseline=baseline,metric=key,
                                       delta=point[j],low=lo[j],high=hi[j],change_from_free=point[j]-contrast(raw_a,raw_b,0)[j]))
    for file,rows in [('daily',daily),('operations',operations),('effects',effects)]:
        pd.DataFrame(rows).to_csv(out/f'{file}.csv',index=False,mode='x')


if __name__=='__main__':
    summarize()
