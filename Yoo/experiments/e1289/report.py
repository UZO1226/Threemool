"""Compute paired endpoint contrasts and measured exposure to the intervention."""
import numpy as np
import pandas as pd
from fixed_control import root,out

with np.load(root/'e1287/inputs.npz') as z:
    days,blocks=z['days'],z['blocks']
    obs=z['state'][:,1:96]
    zone=z['zone'][:,:95]
daily=[]
effects=[]
exposure=[]
for model in ('legacy','mapped'):
    with np.load(out/f'{model}.npz') as z:
        states,flows,rates=z['states'],z['flows'],z['rates']
        np.testing.assert_array_equal(days,z['days'])
    with np.load(root/'e1288'/f'{model}.npz') as z:
        u=z['states'][0]
        base=z['flows'][0]
        np.testing.assert_array_equal(days,z['days'])
        np.testing.assert_array_equal(base,np.broadcast_to(.982*zone[:,None],base.shape))
    logged=np.broadcast_to(obs[:,None],u.shape)
    rng=np.random.default_rng(0)
    ids=np.column_stack([rng.choice(g,(3000,len(g))) for b in np.unique(blocks) for g in [np.flatnonzero(blocks==b)]])
    for k,rate in enumerate(rates):
        moved=np.abs(flows[k,1]-base).sum(-1)/2
        disagree=np.any(abs(flows[k,1]-flows[k,0])>1e-8,axis=-1)
        exposure.append(dict(model=model,rate=rate,moved_pct=100*moved.sum()/base.sum(),
                      different_pct=100*disagree.mean(),at_target_pct=100*np.isclose(moved,rate*base.sum(-1),rtol=0,atol=1e-9).mean()))
        values={}
        for arm,x in [('fixed',states[k,0]),('rank',states[k,1]),('uniform',u),('logged',logged)]:
            nh=(x[...,0]>4).sum(-1).mean(1)*15
            do=(x[...,2:].max(-1)>2).sum(-1).mean(1)*15
            values[arm]=np.column_stack((nh,do))
            daily.extend(dict(model=model,rate=rate,arm=arm,day=d,nh=n,do=q) for d,n,q in zip(days,nh,do))
        for ref in ('fixed','uniform','logged'):
            diff=values['rank']-values[ref]
            mean=diff.mean(0)
            lo,hi=np.quantile(diff[ids].mean(1),[.025,.975],axis=0)
            effects.append(dict(model=model,rate=rate,reference=ref,nh=mean[0],nh_lo=lo[0],nh_hi=hi[0],do=mean[1],do_lo=lo[1],do_hi=hi[1]))
exp=pd.DataFrame(exposure)
ef=pd.DataFrame(effects)
gates=[]
for model in ('legacy','mapped'):
    vol=exp[exp.model==model].set_index('rate').moved_pct
    factor=vol.loc[.01]/vol.loc[.0022]
    row=ef[(ef.model==model)&(ef.rate==.01)&(ef.reference=='fixed')].iloc[0]
    gates.append(dict(model=model,factor=factor,passed=bool(factor>=3 and row.do_hi<0 and row.nh<=0)))
for name,table in [('daily',pd.DataFrame(daily)),('effects',ef),('exposure',exp),('gates',pd.DataFrame(gates))]:
    table.to_csv(out/(name+'.csv'),mode='x',index=False)
    if name!='daily': print(table.round(4).to_string(index=False))
