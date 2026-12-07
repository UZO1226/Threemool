"""Independently reconstruct actions, individual transitions, outcomes and gates."""
import numpy as np
import pandas as pd
from allocation import Dynamics,models,root,out

daily=pd.read_csv(out/'daily.csv').set_index(['world','arm','day']).sort_index()
effects=pd.read_csv(out/'effects.csv').set_index(['world','reference']).sort_index()
gates=pd.read_csv(out/'gates.csv').set_index(['world','reference']).sort_index()
with np.load(root/'e1287/inputs.npz') as z:
    states,exo,zone,dates,blocks=[z[k] for k in ('state','exo','zone','days','blocks')]
rng=np.random.default_rng(0)
ids=np.column_stack([rng.choice(g,(3000,len(g))) for b in sorted(set(blocks)) for g in [np.flatnonzero(blocks==b)]])
w=np.stack([np.bincount(idx,minlength=45) for idx in ids])/45
for world in ('legacy','mapped'):
    model=Dynamics(models[world])
    with np.load(out/f'{world}.npz') as z:
        paths,applied=z['states'],z['flows']
        np.testing.assert_array_equal(z['days'],dates)
        np.testing.assert_array_equal(z['blocks'],blocks)
    assert paths.shape==applied.shape==(3,45,5,95,5) and np.isfinite(paths).all()
    for d,day in enumerate(dates):
        logged=zone[d,:95]
        obs=states[d,1:96]
        logrow=[logged.sum()/4,15*(obs[:,0]>4).sum(),15*(obs[:,2:].max(-1)>2).sum()]
        np.testing.assert_allclose(daily.loc[(world,'logged',day)],logrow,atol=1e-9)
        for j,arm in enumerate(('uniform','high','reverse')):
            p=paths[j,d]
            f=applied[j,d]
            expected=np.broadcast_to(.982*logged,f.shape).copy()
            if j:
                prev=np.concatenate((np.broadcast_to(states[d,0],(5,1,5)),p[:,:-1]),axis=1)
                for m in range(5):
                    for t,q in enumerate(prev[m,:,2:]):
                        top=max(range(3),key=q.__getitem__)+2
                        bottom=min(range(3),key=q.__getitem__)+2
                        if top==bottom: continue
                        amount=min(logged[t,top],logged[t,bottom])*.018*(1 if j==1 else -1)
                        expected[m,t,top]-=amount
                        expected[m,t,bottom]+=amount
            np.testing.assert_allclose(f,expected,rtol=0,atol=1e-10)
            values=[f.sum()/20,3*(p[...,0]>4).sum(),3*(p[...,2:]>2).any(-1).sum()]
            np.testing.assert_allclose(daily.loc[(world,arm,day)],values,rtol=0,atol=1e-9)
            if d in (0,22,44):
                m,t={0:(1,0),22:(2,33),44:(4,88)}[d]
                def point(s,air,last):
                    x=np.r_[s,exo[d,t],air/1000.,last/1000.][None]
                    return np.clip(s+[fit.predict(x)[0] for fit in model.models[m]],0,model.hi)
                ref=point(states[d,t],logged[t],logged[max(0,t-1)])
                raw=point(p[m,t-1] if t else states[d,0],f[m,t],f[m,t-1] if t else logged[0])
                np.testing.assert_allclose(p[m,t],np.maximum(0,obs[t]+(raw-ref)),rtol=0,atol=1e-9)
    for other in ('uniform','reverse','logged'):
        v=(daily.loc[(world,'high')]-daily.loc[(world,other)]).loc[dates]
        table=effects.loc[(world,other)]
        for n in ('air','nh','do'):
            q=np.quantile(w@v[n],[.025,.975])
            np.testing.assert_allclose(table[[n,n+'_lo',n+'_hi']],[v[n].mean(),*q],atol=1e-9)
        passed=(v.nh.mean()<=0 and (v['do'].mean()<=0 if other=='logged' else np.quantile(w@v['do'],.975)<0))
        assert gates.loc[(world,other),'passed']==passed
    print(world,'all actions, daily rows, nine independent transitions and all gates verified')
