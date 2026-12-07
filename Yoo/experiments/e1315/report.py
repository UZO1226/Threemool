"""Exact order averages and block-stratified day bootstrap of pooled event rates."""
from itertools import permutations, product

import numpy as np
import pandas as pd

from diagnose import out, models

names = ('member','future_inputs','residual')
cells, estimates = [], []
for model in models:
    with np.load(out/f'{model}.npz') as z:
        costs,day,blocks = z['costs'],z['day'],z['blocks']
    diff = costs[...,1,:] - costs[...,0,:]
    win = (diff.max(-1)<=0) & (diff.min(-1)<0)
    tie = (diff==0).all(-1)
    for group,inputs,residual in product(range(3),range(2),range(2)):
        k = (group,inputs,residual)
        cells.append([model,group,inputs,residual,len(day),win[k].sum(),tie[k].sum(),
                      (diff[k].max(-1)>0).sum(),(diff[k][:,0]<0).sum(),(diff[k][:,1]<0).sum()])
    contributions = np.zeros((3,len(day)))
    for order in permutations(range(3)):
        k = [0,0,0]
        for factor in order:
            prev = win[tuple(k)].astype(int)
            k[factor] = 1
            contributions[factor] += (win[tuple(k)] - prev)/6
    np.testing.assert_allclose(contributions.sum(0),win[1,1,1].astype(int)-win[0,0,0],atol=1e-12)
    gen = np.random.default_rng(0)
    draw = np.column_stack([gen.choice(g,(3000,len(g))) for b in np.unique(blocks)
                            for g in [np.flatnonzero(blocks==b)]])
    total = np.bincount(day,minlength=len(blocks))[draw].sum(1)
    assert total.min()>0
    def estimate(label, values):
        sums = np.bincount(day,weights=values,minlength=len(blocks))
        lo,hi = np.percentile(100*sums[draw].sum(1)/total,[2.5,97.5])
        estimates.append([model,label,100*values.mean(),lo,hi])
    for i,label in enumerate(names):
        estimate(label,contributions[i])
        for j in range(i):
            estimate(label+' minus '+names[j],contributions[i]-contributions[j])
    for inputs,residual in product(range(2),repeat=2):
        estimate(f'held mapping effect {inputs} {residual}',
                 win[1,inputs,residual].astype(int)-win[2,inputs,residual])
for file,rows,cols in [('cells',cells,'model group inputs residual n improved tied worsened nh4_lower do_lower'),
                       ('attribution',estimates,'model contrast pp lo hi')]:
    df = pd.DataFrame(rows,columns=cols.split())
    df.to_csv(out/f'{file}.csv',index=False,mode='x')
    print(df.round(2).to_string(index=False))
