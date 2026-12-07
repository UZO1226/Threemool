"""Paired daily comparisons and a within-date/member intervention-count control."""
import numpy as np
import pandas as pd
from run import out,root,models,menu

with np.load(root/'e1287/inputs.npz') as z:
    raw=z['zone'][:,:95]
    init=z['state'][:,0]
    days,blocks=z['days'],z['blocks']
rng=np.random.default_rng(0)
draw=np.column_stack([rng.choice(g,(3000,len(g))) for k in np.unique(blocks) for g in [np.flatnonzero(blocks==k)]])
daily=[]
effects=[]
events=[]
for name in models:
    with np.load(out/f'{name}.npz') as z:
        q,ch=z['states'],z['choice']
        np.testing.assert_array_equal(days,z['days'])
        np.testing.assert_array_equal(blocks,z['blocks'])
    with np.load(root/f'e1302/{name}.npz') as z:
        base=z['states'][:3]
        flows=menu(raw,*z['flows'][2:4])
    with np.load(root/f'e1310/{name}.npz') as z:
        a,x=z['states'][[0,3]]
        sx,proposal=z['scores'][3],z['choices'][3]
    with np.load(root/f'e1308/{name}.npz') as z:
        shadow=np.concatenate([x[None],z['shadow']])
    paths=dict(zip('TBLUH',list(q)+list(base)))
    paths['A']=a
    d,m,t=np.indices(ch.shape[1:])
    metrics={}
    for label,path in paths.items():
        v=np.stack([(path[...,0]>4).sum(-1),(path[...,2:]>2).any(-1).sum(-1)],axis=-1).mean(1)*15
        metrics[label]=v
        if label in ('T','B'):
            code=ch['TB'.index(label)]
            air=flows[code,d,t].sum(2).mean(1)*.25
            np.testing.assert_allclose(air.sum(1),.982*raw.sum((1,2))*.25,rtol=1e-12)
            for day,date in enumerate(days):
                daily.append([name,label,date,*v[day],np.count_nonzero(code[day]),*air[day]])
    for b in ('L','U','B','A','H'):
        delta=metrics['T']-metrics[b]
        ci=np.percentile(delta[draw].mean(1),[2.5,97.5],axis=0)
        for j,metric in enumerate(('nh4','max_do')):
            effects.append([name,b,metric,delta[:,j].mean(),*ci[:,j]])
    gain=sx[...,0,1]-sx[d,m,t,proposal,1]
    possible=np.isfinite(gain)&(proposal!=0)
    chosen=possible&(gain>.01)
    high=(shadow[...,2:]>2).any(-1)
    switched=high[proposal,d,m,t]
    prevented=possible&high[0]&~switched
    induced=possible&~high[0]&switched
    n=possible.sum(-1)
    k=chosen.sum(-1)
    prob=np.divide(k,n,out=np.zeros_like(k,dtype=float),where=n!=0)
    for day,date in enumerate(days):
        events.append([name,date,n[day].sum(),k[day].sum(),(chosen[day]&prevented[day]).sum(),
                       (chosen[day]&induced[day]).sum(),prob[day]@prevented[day].sum(-1),
                       prob[day]@induced[day].sum(-1)])
for file,rows,cols in [('daily',daily,'model arm day nh4 max_do non_h zone1 zone2 zone3 zone4 zone5'),
                       ('effects',effects,'model base metric delta lo hi'),
                       ('shadow',events,'model day proposals accepted prevented induced random_prevented random_induced')]:
    pd.DataFrame(rows,columns=cols.split()).to_csv(out/f'{file}.csv',index=False,mode='x')
