"""Independently reconstruct paired volumes, sensor dispatch, paths and contrasts."""
import numpy as np
import pandas as pd
from timing import root, out, models, Dynamics, arms

raw=np.load(root/'e1287/inputs.npz')
days,blocks,obs,exo,zone=[raw[k] for k in ('days','blocks','state','exo','zone')]
daily=pd.read_csv(out/'daily.csv').set_index(['model','arm','day']).sort_index()
effects=pd.read_csv(out/'effects.csv')
balances=pd.read_csv(out/'balance.csv').set_index('model')
assert len(daily)==360 and len(effects)==30 and len(balances)==2
rng=np.random.default_rng(0)
draw=np.column_stack([rng.choice(g,(3000,len(g))) for b in np.unique(blocks) for g in [np.flatnonzero(blocks==b)]])
d,m,t=np.indices((len(days),5,95)).reshape(3,-1)
for name in models:
    dyn=Dynamics(models[name])
    factual=np.load(root/f'e1287/{name}.npz')['factual']
    z=np.load(out/f'{name}.npz')
    np.testing.assert_array_equal(z['days'],days)
    np.testing.assert_array_equal(z['blocks'],blocks)
    np.testing.assert_array_equal(z['arms'],arms)
    state,flow=z['states'],z['flows']
    pre=np.maximum(t-1,0)
    sensor=np.where((t==0)[:,None],obs[d,0],state[0,d,m,pre])
    rt=zone[d,t].sum(1)
    nh,do=sensor[:,0]>4,(sensor[:,2:]>2).any(1)
    first=(t<88)&(t%8<4)
    shift=np.where(first&(nh&~do),.009*rt,np.where(first&(do&~nh),-.009*rt,0.))
    offsets=shift.reshape(len(days),5,95)
    err=[]
    for j in range(0,88,8):
        v=offsets[:,:,j:j+4].copy()
        cap=.018*zone[:,None,j+4:j+8].sum(-1)
        offsets[:,:,j+4:j+8]=-np.sign(v)*np.minimum(np.abs(v),cap)
        err.append(.25*np.abs(v+offsets[:,:,j+4:j+8]))
    np.testing.assert_allclose(z['shift'],offsets,atol=1e-10,rtol=0)
    np.testing.assert_allclose(flow[0]+flow[1],2*flow[2],atol=1e-10,rtol=0)
    air=[]; measures={}
    for a,label in enumerate(arms):
        applied=flow[a,d,m,t]
        expected_total=rt if a==3 else .982*rt+(shift if a==0 else -shift if a==1 else 0)
        np.testing.assert_allclose(applied.sum(-1),expected_total,atol=1e-9,rtol=0)
        np.testing.assert_allclose(applied*rt[:,None],zone[d,t]*expected_total[:,None],rtol=1e-13,atol=1e-9)
        assert (applied>=.964*zone[d,t]-1e-9).all() and (applied<=zone[d,t]+1e-9).all()
        old=np.where((t==0)[:,None],zone[d,0],flow[a,d,m,pre])
        cur=np.where((t==0)[:,None],obs[d,0],state[a,d,m,pre])
        nxt=dyn.step(cur,exo[d,t],applied,old,m)
        np.testing.assert_allclose(state[a,d,m,t],np.maximum(0,obs[d,t+1]+(nxt-factual[d,m,t])),atol=1e-10,rtol=0)
        day_volume=flow[a].sum(-1).sum(-1)*.25
        air.append(day_volume)
        arr=state[a]
        vals=np.column_stack([(arr[...,0]>4).sum((1,2))*3,(arr[...,2:].max(-1)>2).sum((1,2))*3,day_volume.mean(1)])
        measures[label]=vals
        np.testing.assert_allclose(daily.loc[name,label].loc[days].values,vals)
    budget=np.stack(err)
    opening=offsets[:,:,:88].reshape(len(days),5,11,8)[...,:4]
    stats=[(opening>0).sum(),(opening<0).sum(),(~opening.any((2,3))).sum(),(~opening.any((1,2,3))).sum(),
           (budget>1e-9).sum(),budget.max(),np.max(100*abs(air[0]/air[2]-1)),np.max(100*abs(air[0]/air[1]-1)),
           100*(1-np.mean(air[0])/np.mean(air[3])),abs(opening).sum((2,3)).mean()/4]
    np.testing.assert_allclose(balances.loc[name].values,stats,atol=1e-10)
    for r in effects[effects.model==name].itertuples():
        diff=(measures[r.arm]-measures[r.base])[:,['nh4','max_do','air'].index(r.metric)]
        np.testing.assert_allclose([r.delta,r.lo,r.hi],[diff.mean(),*np.percentile(diff[draw].mean(1),[2.5,97.5])],atol=1e-9)
    print(name,'All',len(t)*4,'transitions, starts, paired volumes, bounds and 15 intervals passed.')
