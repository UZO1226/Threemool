"""Replay the accounting with a scalar ledger and check archived state transitions."""
import numpy as np
import pandas as pd
from recovery import root,out,models,Dynamics,arms,pairs

z=np.load(root/'e1287/inputs.npz')
days,blocks,obs,exo,zone=[z[k] for k in ('days','blocks','state','exo','zone')]
daily=pd.read_csv(out/'daily.csv').set_index(['model','arm','day']).sort_index()
effects=pd.read_csv(out/'effects.csv')
mechanism=pd.read_csv(out/'mechanism.csv').set_index(['model','arm'])
repayments=pd.read_csv(out/'repayments.csv')
assert len(daily)==540 and len(effects)==42 and len(mechanism)==6
rng=np.random.default_rng(0)
draw=np.column_stack([rng.choice(g,(3000,len(g))) for b in np.unique(blocks) for g in [np.flatnonzero(blocks==b)]])
d,m,t=np.indices((45,5,95)).reshape(3,-1)
for name in models:
    arc=np.load(out/f'{name}.npz')
    states,flows,event,terminal=[arc[k] for k in ('states','flows','events','terminal')]
    np.testing.assert_array_equal(arc['days'],days)
    np.testing.assert_array_equal(arc['blocks'],blocks)
    np.testing.assert_array_equal(arc['arms'],arms)
    total=zone[:,:95].sum(-1)
    applied=.25*(flows-flows[4]).sum(-1)
    np.testing.assert_allclose(applied[0],-applied[3],atol=1e-9)
    np.testing.assert_allclose(flows[5],np.broadcast_to(zone[:,None,:95],flows[5].shape))
    np.testing.assert_allclose(flows[4],.982*flows[5],rtol=0,atol=0)
    facts=np.load(root/f'e1287/{name}.npz')['factual']; dyn=Dynamics(models[name])
    metrics={};air={}
    for arm,label in enumerate(arms):
        q=np.where((t==0)[:,None],obs[d,0],states[arm,d,m,np.maximum(0,t-1)])
        prev=np.where((t==0)[:,None],zone[d,0],flows[arm,d,m,np.maximum(0,t-1)])
        f=flows[arm,d,m,t]
        np.testing.assert_allclose(f*total[d,t,None],zone[d,t]*f.sum(-1,keepdims=True),rtol=1e-13,atol=1e-9)
        assert (f>=.964*zone[d,t]-1e-9).all() and (f<=zone[d,t]+1e-9).all()
        pred=dyn.step(q,exo[d,t],f,prev,m)
        np.testing.assert_allclose(states[arm,d,m,t],np.maximum(0,obs[d,t+1]+(pred-facts[d,m,t])),rtol=0,atol=1e-10)
        air[label]=flows[arm].sum(-1).sum(-1)/4
        st=states[arm]
        metrics[label]=np.column_stack([3*(st[...,0]>4).sum((1,2)),3*(st[...,2:].max(-1)>2).sum((1,2)),air[label].mean(1)])
        np.testing.assert_allclose(daily.loc[name,label].loc[days].values,metrics[label])
        if arm>=3: continue
        sensor=q.reshape(45,5,95,5)
        records=[]; expected=np.zeros((45,5,95)); marks=np.zeros_like(event[arm])
        for i,j in np.ndindex(45,5):
            opening=None
            for k in range(95):
                nh=sensor[i,j,k,0]>4
                do=max(sensor[i,j,k,2:])>2
                vol=total[i,k]/4
                if opening is None:
                    if k>78 or nh==do or vol==0: continue
                    sign=1 if nh else -1
                    owed=vol*.009
                    opening=k;started=False
                    expected[i,j,k]=owed*sign
                    marks[i,j,k]=sign
                else:
                    age=k-opening
                    if not started:
                        if age<4: continue
                        if sign==1 and age<12 and (label=='F12' or (label=='H' and nh)): continue
                        records.append([days[i],j,opening,k,sign,age,int(nh)])
                    marks[i,j,k]=(3 if started else 2)*sign
                    repaid=min(owed,vol*.018)
                    expected[i,j,k]=-sign*repaid
                    started=True
                    owed-=repaid
                    if owed==0: opening=None
            np.testing.assert_allclose(terminal[arm,i,j],owed*sign if opening is not None else 0,atol=1e-10)
        np.testing.assert_array_equal(marks,event[arm])
        np.testing.assert_allclose(expected,applied[arm],atol=1e-10,rtol=0)
        sub=repayments[(repayments.model==name)&(repayments.arm==label)]
        assert records==sub.iloc[:,2:].values.tolist()
        advance=sub[sub.direction==1]
        opens=abs(marks)==1
        info=[(marks==1).sum(),(marks==-1).sum(),opens.any((1,2)).sum(),abs(expected*opens).sum(-1).mean(),
              len(advance),advance.nh4_high.sum(),advance.lag.mean(),(advance.lag==12).sum(),abs(terminal[arm]).max()]
        np.testing.assert_allclose(mechanism.loc[name,label].values,info,atol=1e-10)
    for row in effects[effects.model==name].itertuples():
        v=(metrics[row.arm]-metrics[row.base])[:,('nh4','max_do','air').index(row.metric)]
        gap=100*np.max(abs(air[row.arm]/air[row.base]-1))
        np.testing.assert_allclose([row.delta,row.lo,row.hi,row.max_air_gap_pct],
            [v.mean(),*np.percentile(v[draw].mean(1),[2.5,97.5]),gap],atol=1e-9)
    print(name,45*5*95*6,'transitions, three scalar ledgers, all payment events and 21 intervals passed.')
