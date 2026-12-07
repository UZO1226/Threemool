"""Paired daily quality results at identical instantaneous airflow."""
import numpy as np
import pandas as pd
from allocation import root,out
daily=[]
rows=[]
gates=[]
with np.load(root/'e1287/inputs.npz') as src:
    days=src['days']
    obs=src['state'][:,1:96]
    logged=src['zone'][:,:95].sum(axis=(1,2))/4
    observed=np.stack([logged,15*(obs[...,0]>4).sum(1),15*(obs[...,2:].max(-1)>2).sum(1)],axis=-1)
for world in ('legacy','mapped'):
    with np.load(out/f'{world}.npz') as z:
        x,flow,blocks=z['states'],z['flows'],z['blocks']
        np.testing.assert_array_equal(days,z['days'])
        assert list(z['arms'])==['uniform','high','reverse']
    air=flow.sum(axis=(-1,-2)).mean(axis=2)/4
    nh=15*(x[...,0]>4).sum(-1).mean(axis=2)
    do=15*(x[...,2:].max(-1)>2).sum(-1).mean(axis=2)
    values=np.concatenate((np.stack([air,nh,do],axis=-1),observed[None]))
    names=['uniform','high','reverse','logged']
    for k,name in enumerate(names):
        for day,vals in zip(days,values[k]):
            daily.append(dict(world=world,arm=name,day=day,air=vals[0],nh=vals[1],do=vals[2]))
    rng=np.random.default_rng(0)
    ids=np.column_stack([rng.choice(g,(3000,len(g))) for b in np.unique(blocks) for g in [np.flatnonzero(blocks==b)]])
    for other in (0,2,3):
        diff=values[1]-values[other]
        means=diff.mean(axis=0)
        lo,hi=np.quantile(diff[ids].mean(axis=1),[.025,.975],axis=0)
        row=dict(world=world,reference=names[other])
        for j,n in enumerate(('air','nh','do')):
            row[n],row[n+'_lo'],row[n+'_hi']=means[j],lo[j],hi[j]
        rows.append(row)
        gates.append(dict(world=world,reference=names[other],passed=bool((means[1]<=0) and (means[2]<=0 if other==3 else hi[2]<0))))
for name,items in [('daily',daily),('effects',rows),('gates',gates)]:
    tab=pd.DataFrame(items)
    tab.to_csv(out/(name+'.csv'),mode='x',index=False)
    if name!='daily': print(tab.round(4).to_string(index=False))
