"""Recompute sampled full candidate forecasts and every realized branch and endpoint."""
import numpy as np
import pandas as pd
from pulse import out,root,models,Dynamics

inputs=np.load(root/'e1287/inputs.npz')
days,blocks,raw,state,exo=[inputs[k] for k in ('days','blocks','zone','state','exo')]
daily=pd.read_csv(out/'daily.csv').set_index(['model','arm','day']).sort_index()
pulses=pd.read_csv(out/'pulses.csv').set_index(['model','arm','day']).sort_index()
effects=pd.read_csv(out/'effects.csv')
assert (len(daily),len(pulses),len(effects))==(360,180,20)
rng=np.random.default_rng(0)
draw=np.column_stack([rng.choice(g,(3000,len(g))) for b in sorted(set(blocks)) for g in [np.flatnonzero(blocks==b)]])
for name in models:
    z=np.load(out/f'{name}.npz')
    np.testing.assert_array_equal(z['days'],days)
    np.testing.assert_array_equal(z['blocks'],blocks)
    base=np.load(root/f'e1302/{name}.npz')
    flow=[.982*raw[:,:95],*base['flows'][2:4]]
    for j in (2,3,4):
        other=raw[:,:95].copy();other[...,j]=0
        total=other.sum(-1)
        shift=.018*np.minimum(raw[:,:95,j],total)
        adj=other*np.divide(shift,total,out=np.zeros_like(shift),where=total>0)[...,None]
        adj[...,j]=-shift
        flow.append(.982*raw[:,:95]+adj)
    flow=np.stack(flow)
    factual=np.load(root/f'e1287/{name}.npz')['factual']
    evaluator=Dynamics(models[name]); planner=Dynamics(models['mapped'])
    metrics={}
    for label,path in zip(('P4','P1','L','U'),[*z['states'],*base['states'][:2]]):
        minutes=15*np.stack([(path[...,0]>4).sum(-1),(path[...,2:]>2).any(-1).sum(-1)],axis=-1).mean(1)
        metrics[label]=minutes
        row=daily.loc[name,label].loc[days]
        np.testing.assert_allclose(row[['nh4','max_do']],minutes,atol=1e-10)
        np.testing.assert_allclose(row.air,raw[:,:95].sum((1,2))*.25*(1 if label=='L' else .982))
    for a,(label,horizon) in enumerate(zip(('P4','P1'),(4,1))):
        path=z['states'][a]
        cmd=z['choice'][a].flatten()
        counts=z['costs'][a].reshape(-1,6,2)
        realized=z['realized'][a].reshape(-1,2,2)
        cur=np.concatenate([np.broadcast_to(state[:,None,:1],path[:,:,:1].shape),path[:,:,:-1]],axis=2).reshape(-1,5)
        d,m,t=np.indices(path.shape[:-1]).reshape(3,-1)
        oldcode=z['choice'][a,d,m,np.maximum(0,t-1)]
        prev=np.where((t==0)[:,None],raw[d,0],flow[oldcode,d,np.maximum(0,t-1)])
        air=flow[cmd,d,t]
        np.testing.assert_allclose(air.sum(-1),.982*raw[d,t].sum(-1),rtol=1e-13)
        assert ((air>=.964*raw[d,t]-1e-9)&(air<=raw[d,t]+1e-9)).all()
        nxt=evaluator.step(cur,exo[d,t],air,prev,m)
        np.testing.assert_allclose(np.maximum(0,state[d,t+1]+(nxt-factual[d,m,t])),path.reshape(-1,5),atol=1e-10,rtol=0)
        evaluated=counts[:,0].any(1)
        assert (counts[:,0]>=0).all() and (counts[~evaluated,1:]==-1).all()
        assert (counts[evaluated]>=0).all()
        legal=(counts<=counts[:,:1]).all(-1)&(counts>=0).all(-1)
        want=np.argmin(np.where(legal,counts.sum(-1),1000),axis=1)
        np.testing.assert_array_equal(want,cmd)
        n=len(cmd)
        gen=np.random.default_rng(314+a)
        batches=[gen.choice(n,80,replace=False),np.array([n-1])]
        for group in (np.flatnonzero(cmd),np.flatnonzero(evaluated)):
            batches.append(gen.choice(group,min(35,len(group)),replace=False))
        sample=np.unique(np.concatenate(batches))
        for code in range(6):
            ix=sample
            # Evaluate each remaining ensemble member's whole path, separately for each test case.
            rebuilt=np.zeros((len(ix),2),int)
            for offset in range(1,5):
                member=(m[ix]+offset)%5
                q=cur[ix];old=prev[ix]
                for step in range(horizon):
                    f=flow[code if step==0 else 0,d[ix],t[ix]]
                    q=planner.step(q,exo[d[ix],t[ix]],f,old,member)
                    rebuilt+=(t[ix]+step<95)[:,None]*np.c_[q[:,0]>4,q[:,2:].max(-1)>2]
                    old=f
            include=np.ones(len(ix),bool) if code==0 else evaluated[ix]
            np.testing.assert_array_equal(rebuilt[include],counts[ix[include],code])
        assert (realized[cmd==0]==-1).all()
        switch=np.flatnonzero(cmd)
        for branch in (0,1):
            expected=np.zeros((len(switch),2),int)
            q=cur[switch].copy();old=prev[switch].copy()
            for step in range(horizon):
                loc=np.flatnonzero(t[switch]+step<95)
                if not len(loc):continue
                ix=switch[loc]; u=t[ix]+step
                f=flow[cmd[ix] if step==0 and branch==1 else 0,d[ix],u]
                pred=evaluator.step(q[loc],exo[d[ix],u],f,old[loc],m[ix])
                q[loc]=np.maximum(0,state[d[ix],u+1]+(pred-factual[d[ix],m[ix],u]))
                old[loc]=f
                expected[loc]+=np.c_[q[loc,0]>4,q[loc,2:].max(-1)>2]
            np.testing.assert_array_equal(expected,realized[switch,branch])
        for j,date in enumerate(days):
            rr=realized[(d==j)&(cmd!=0)]
            delta=rr[:,1]-rr[:,0]
            win=(delta.min(1)<0)&(delta.max(1)<=0)
            vals=[len(rr),win.sum(),(delta==0).all(1).sum(),(delta.max(1)>0).sum(),*delta.sum(0)]
            np.testing.assert_array_equal(pulses.loc[name,label,date],vals)
        print(name,label,'forecast samples',len(sample),'all switches',len(switch),'and 21,375 transitions verified')
    for r in effects[effects.model==name].itertuples():
        delta=(metrics[r.arm]-metrics[r.base])[:,int(r.metric=='max_do')]
        np.testing.assert_allclose([r.delta,r.lo,r.hi],[delta.mean(),*np.percentile(delta[draw].mean(1),[2.5,97.5])],atol=1e-10)
print('All daily rows, branch categories and 20 registered intervals passed.')
