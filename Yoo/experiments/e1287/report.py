"""Compute paired primary comparisons and quality endpoints per development day."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
out=Path(os.getenv('E1287_OUT','/home/jio/fcsrl_src/results/e1287'))
with np.load(out/'inputs.npz') as z:
    days,blocks,ratio=[z[k] for k in ('days','blocks','ratio')]
    volume=z['zone'][:,:95].sum((1,2))/4
rows=[]
for model in ('legacy','mapped'):
    with np.load(out/f'{model}.npz') as z:
        direct,full,obs,factual=(z[k] for k in ('direct','full','observed','factual'))
        np.testing.assert_array_equal(days,z['days'])
    if model=='legacy': nitrogen=factual[...,:2].copy()
    else: np.testing.assert_array_equal(nitrogen,factual[...,:2])
    ddo=direct[...,3]-obs[None,:,None,:,3]
    dn=full[...,0]-obs[:,None,:,0]
    def minutes(x,y,limit):
        return ((x>limit).astype(int)-(y>limit)).sum(-1).mean(1)*15
    nhm=minutes(full[...,0],obs[:,None,:,0],4)
    dom=minutes(full[...,2:].max(-1),obs[:,None,:,2:].max(-1),2)
    pct=100*(ddo>1e-6).mean(axis=(2,3))
    down=100*(dn< -1e-6).mean(axis=(1,2))
    for i,d in enumerate(days):
        rows.append(dict(model=model,day=d,do2_up=pct[0,i],air2_up=pct[1,i],air4_up=pct[2,i],
                         nh_down=down[i],nh_minutes=nhm[i],do_minutes=dom[i],
                         logged_volume=volume[i],trim_volume=volume[i]*ratio[i].mean()))
df=pd.DataFrame(rows)
df.to_csv(out/'daily.csv',index=False,mode='x')
rng=np.random.default_rng(0)
draws=np.column_stack([rng.choice(g,(3000,len(g))) for b in np.unique(blocks) for g in [np.flatnonzero(blocks==b)]])
a=df[df.model=='legacy'].set_index('day')
b=df[df.model=='mapped'].set_index('day')
effects=[]
for key in ('do2_up','nh_down','nh_minutes','do_minutes'):
    delta=(b[key]-a[key]).loc[days].to_numpy()
    lo,hi=np.quantile(delta[draws].mean(1),[.025,.975])
    effects.append(dict(metric=key,legacy=a[key].mean(),mapped=b[key].mean(),delta=delta.mean(),low=lo,high=hi))
tab=pd.DataFrame(effects)
tab.to_csv(out/'effects.csv',index=False,mode='x')
print(tab.round(4).to_string(index=False))
print(df.groupby('model')[['air2_up','air4_up']].mean().to_string())
print('uniform volume change %',100*(a.trim_volume.sum()/a.logged_volume.sum()-1))
