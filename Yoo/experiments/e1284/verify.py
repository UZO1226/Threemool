"""Reconstruct decisions, totals, effects and selected states independently."""
import numpy as np
import pandas as pd
from local_trim import out,base

daily=pd.read_csv(out/'daily.csv').set_index(['world','alpha','arm','day']).sort_index()
effects=pd.read_csv(out/'effects.csv').set_index(['world','alpha','reference'])
_,records=base.experiment.load_development(None)
for world in ('v11','past148'):
    slow=base.experiment.fast.Dynamics(base.experiment.WORLDS[world])
    with np.load(out/f'{world}.npz') as z:
        dates,blocks,states,flows,initial=(z[k] for k in ('days','blocks','states','flow','initial'))
    assert states.shape==(3,3,45,5,95,5) and np.isfinite(states).all() and states.min()>=0
    rng=np.random.default_rng(0)
    groups=[np.where(blocks==k)[0] for k in sorted(set(blocks))]
    indices=np.column_stack([rng.choice(g,(3000,len(g))) for g in groups])
    weights=np.stack([np.bincount(v,minlength=45) for v in indices])/45
    for i,a in enumerate((0,.5,1)):
        for d,date in enumerate(dates):
            rec=records[date]
            air=rec['zone'][:95].sum(1)
            now=np.column_stack((np.repeat(initial[d,0],5),states[i,1,d,:,:94,0]))
            eligible=np.zeros_like(now,dtype=bool)
            eligible[:,1:]=np.maximum(now[:,1:],now[:,1:]+4*np.diff(now,axis=1))<4
            expected=air*np.where(eligible,.98,1.)
            np.testing.assert_allclose(flows[i,1,d],expected,atol=1e-9,rtol=0)
            np.testing.assert_allclose(flows[i,2,d],air*expected.sum(1)[:,None]/air.sum(),atol=1e-9,rtol=0)
            for j,arm in enumerate(('logged','guard','uniform')):
                x=states[i,j,d]
                row=[flows[i,j,d].sum()/20,3*(x[...,0]>4).sum(),3*(x[...,2:]>2).any(-1).sum()]
                np.testing.assert_allclose(daily.loc[(world,a,arm,date)],row,atol=1e-9)
                if d in (0,19,44):
                    m,t=[(0,0),(3,32),(4,81)][(0,19,44).index(d)]
                    def step(st,flow,prev):
                        return slow.step(st[None],rec['exo'][t:t+1],flow[None],prev[None],np.array([m]))[0]
                    zone=rec['zone']
                    last=zone[max(0,t-1)]
                    ref=step(rec['state'][t],zone[t],last)
                    # Use the actual discrete decision factor for a tree at an exact split.
                    if arm=='guard':
                        f=np.where(eligible[m],.98,1.)
                    elif arm=='uniform':
                        f=np.full(95,flows[i,1,d,m].sum()/flows[i,0,d,m].sum())
                    else:
                        f=np.ones(95)
                    pred=step(x[m,t-1] if t else initial[d],zone[t]*f[t],last*(f[t-1] if t else 1))
                    result=np.maximum(0,pred+a*(rec['state'][t+1]-ref))
                    np.testing.assert_allclose(x[m,t],result,atol=1e-9,rtol=0)
        guard=daily.loc[(world,a,'guard')].loc[dates].to_numpy()
        for other in ('logged','uniform'):
            ref=daily.loc[(world,a,other)].loc[dates].to_numpy()
            diff=weights@(guard-ref)
            diff[:,0]=100*((weights@guard[:,0])/(weights@ref[:,0])-1)
            for j,k in enumerate(('air_pct','nh_min','do_min')):
                q=np.quantile(diff[:,j],[.025,.975])
                np.testing.assert_allclose(q,effects.loc[(world,a,other),[k+'_low',k+'_high']],atol=1e-10)
    print(world,'all cuts, matched volumes, 405 daily rows, bootstrap intervals, 27 slow transitions verified')
