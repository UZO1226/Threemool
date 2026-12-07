"""Summarize downward contributions at entries into a negative NH4 difference."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
out=Path(os.getenv('E1286_OUT','/home/jio/fcsrl_src/results/e1286'))
daily=[]
effects=[]
for world in ('v11','past148'):
    with np.load(out/f'{world}.npz') as z:
        days,blocks,v,phi,obs=[z[k] for k in ('days','blocks','outputs','phi','observed')]
    diff=v[-1]-obs[:,None,:]
    down=diff < -1e-6
    onset=down & ~np.pad(down[:,:,:-1],((0,0),(0,0),(1,0)))
    terms=np.concatenate(((v[0]-obs[:,None,:])[None],phi))
    np.testing.assert_allclose(terms.sum(0),diff,atol=1e-12,rtol=0)
    scores=(-terms*onset).mean(axis=(2,3))
    counts=onset.sum(axis=(1,2))
    for i,day in enumerate(days):
        daily.append(dict(world=world,day=day,count=counts[i],direct=scores[0,i],
                          nh4=scores[1,i],no3=scores[2,i],do=scores[3,i]))
    rng=np.random.default_rng(0)
    draws=np.column_stack([rng.choice(g,(3000,len(g))) for b in np.unique(blocks)
                           for g in [np.flatnonzero(blocks==b)]])
    for j,alt in [(1,'nh4'),(2,'no3')]:
        gap=scores[3]-scores[j]
        lo,hi=np.quantile(gap[draws].mean(axis=1),[.025,.975])
        effects.append(dict(world=world,alternative=alt,gap=gap.mean(),low=lo,high=hi,passes=lo>0))
    print(world,'events',counts.sum(),'dates',(counts>0).sum(),'mean at events (downward positive: direct,NH4,NO3,DO)',scores.sum(1)*475/counts.sum())
pd.DataFrame(daily).to_csv(out/'daily.csv',index=False,mode='x')
tab=pd.DataFrame(effects)
tab.to_csv(out/'contrasts.csv',index=False,mode='x')
print(tab.to_string(index=False))
