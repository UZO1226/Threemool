"""Evaluate paired daily concentration distances and threshold-minute changes."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
out=Path(os.getenv('E1285_OUT','/home/jio/fcsrl_src/results/e1285'))
daily=[]
contrasts=[]
for world in ('v11','past148'):
    with np.load(out/f'{world}.npz') as z:
        states,actual,days,blocks,lengths=[z[k] for k in ('paths','observed','days','blocks','lengths')]
    observed=actual[None,:,None]
    assert states.shape==(4,45,5,95,5) and np.isfinite(states).all()
    rng=np.random.default_rng(0)
    draws=np.column_stack([rng.choice(g,(3000,len(g))) for b in np.unique(blocks)
                           for g in [np.flatnonzero(blocks==b)]])
    for chemical,pred,ref,limit in [('nh',states[...,0],observed[...,0],4),
                                     ('do',states[...,2:].max(-1),observed[...,2:].max(-1),2)]:
        distance=np.abs(pred-ref).mean(axis=(2,3))
        minutes=((pred>limit).astype(int)-(ref>limit)).sum(-1).mean(-1)*15
        for k,h in enumerate(lengths):
            for d,day in enumerate(days):
                daily.append(dict(world=world,chemical=chemical,h=h,date=day,distance=distance[k,d],minutes=minutes[k,d]))
        diff=distance[-1]-distance[0]
        lo,hi=np.quantile(diff[draws].mean(1),[.025,.975])
        contrasts.append(dict(world=world,chemical=chemical,delta=diff.mean(),low=lo,high=hi))
df=pd.DataFrame(daily)
df.to_csv(out/'daily.csv',mode='x',index=False)
tab=df.groupby(['world','chemical','h'])[['distance','minutes']].mean()
tab.to_csv(out/'levels.csv',mode='x')
g=pd.DataFrame(contrasts)
g.to_csv(out/'contrasts.csv',mode='x',index=False)
print(tab.round(4).to_string(),g.round(4).to_string(index=False),sep='\n')
print(df[(df.date.astype(str).str.endswith('09-27'))&(df.chemical=='nh')].to_string(index=False))
