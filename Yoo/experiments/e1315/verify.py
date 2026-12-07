"""Check P4 commands, full counts, bootstrap intervals and exact subset weights."""
from itertools import product
from math import factorial

import numpy as np
import pandas as pd

from diagnose import root, out, models

rows = pd.read_csv(out/'cells.csv').set_index(['model','group','inputs','residual'])
table = pd.read_csv(out/'attribution.csv').set_index(['model','contrast'])
for model in models:
    with np.load(root/f'e1314/{model}.npz') as src, np.load(out/f'{model}.npz') as run:
        cmd = src['choice'][0]
        d,m,t = np.nonzero(cmd)
        for key,value in zip(('day','held','time','chosen'),(d,m,t,cmd[d,m,t])):
            np.testing.assert_array_equal(run[key],value)
        cost = run['costs']
        cap = np.minimum(95-t,4)
        assert np.all(cost>=0)
        for group, size in enumerate((4,1,1)):
            assert np.all(cost[group] <= (size*cap)[None,None,:,None,None])
        for a,k in enumerate([np.zeros(len(d),int),cmd[d,m,t]]):
            np.testing.assert_array_equal(cost[0,0,0,:,a],src['costs'][0,d,m,t,k])
        np.testing.assert_array_equal(cost[1,1,1],src['realized'][0,d,m,t])
        if model=='mapped':
            np.testing.assert_array_equal(cost[1],cost[2])
        diff = cost[...,1,:] - cost[...,0,:]
        good = np.all(diff<=0,-1) & np.any(diff<0,-1)
        weights = []
        counts = np.bincount(d,minlength=len(run['days']))
        rng = np.random.default_rng(0)
        for block in sorted(set(run['blocks'])):
            dates = np.nonzero(run['blocks']==block)[0]
            ids = rng.choice(dates,size=(3000,len(dates)))
            weights.append(np.stack([(ids==i).sum(1) for i in range(len(counts))],axis=1))
        w = sum(weights)
        def check(label,y):
            byday = np.bincount(d,weights=y,minlength=len(counts))
            stats = np.quantile((w @ byday)/(w @ counts)*100,[.025,.975])
            np.testing.assert_allclose(table.loc[(model,label)].values,[y.mean()*100,*stats],atol=1e-9)
        phi = []
        axes = ['member','future_inputs','residual']
        for i in range(3):
            term = np.zeros(len(d))
            for s in product(range(2), repeat=3):
                if s[i]: continue
                nxt = list(s)
                nxt[i]=1
                weight = factorial(sum(s))*factorial(2-sum(s))/6
                term += weight*(good[tuple(nxt)].astype(int)-good[s])
            check(axes[i],term)
            for j,previous in enumerate(phi):
                check(axes[i]+' minus '+axes[j],term-previous)
            phi.append(term)
        for group,inputs,residual in product(range(3),range(2),range(2)):
            key = (group,inputs,residual)
            v = diff[key]
            np.testing.assert_array_equal(rows.loc[(model,*key)], [len(d),good[key].sum(),
                np.all(v==0,1).sum(),np.any(v>0,1).sum(),*(v<0).sum(0)])
            if group==1:
                check(f'held mapping effect {inputs} {residual}',good[key].astype(int)-good[2,inputs,residual])
    print(model,len(d),'events, 12 cells, 10 contrasts with confidence intervals checked')
