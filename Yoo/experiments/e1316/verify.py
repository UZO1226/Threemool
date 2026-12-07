"""Rebuild all applied transitions and a sample of individual candidate rollouts."""
import numpy as np
import pandas as pd
from support import out, root, models, Dynamics

z=np.load(root/'e1287/inputs.npz')
days,blocks,logged,exo,zone=[z[k] for k in ('days','blocks','state','exo','zone')]
daily=pd.read_csv(out/'daily.csv').set_index(['model','arm','day'])
effects=pd.read_csv(out/'effects.csv')
assert len(daily)==450 and len(effects)==28
rng=np.random.default_rng(0)
draw=np.column_stack([rng.choice(g,(3000,len(g))) for b in np.unique(blocks) for g in [np.where(blocks==b)[0]]])
for name in models:
    arc=np.load(out/f'{name}.npz')
    base=np.load(root/f'e1302/{name}.npz')
    p4=np.load(root/f'e1314/{name}.npz')
    for archive in [arc,base,p4]:
        np.testing.assert_array_equal(days,archive['days'])
    fact=np.load(root/f'e1287/{name}.npz')['factual']
    planner,evaluator=Dynamics(models['mapped']),Dynamics(models[name])
    raw=zone[:,:95]; flows=[raw*.982,*base['flows'][2:4]]
    for j in (2,3,4):
        other=raw.copy();other[...,j]=0
        total=other.sum(-1)
        amount=.018*np.minimum(raw[...,j],total)
        extra=other*np.divide(amount,total,out=np.zeros_like(amount),where=total>0)[...,None]
        extra[...,j]=-amount
        flows.append(raw*.982+extra)
    air=np.stack(flows)
    np.testing.assert_allclose(air.sum(-1),np.broadcast_to(raw.sum(-1)*.982,air.shape[:-1]),atol=1e-9,rtol=0)
    assert (air>=.964*raw-1e-9).all() and (air<=raw+1e-9).all()
    traj=arc['states']
    for a,label in enumerate(('V2','G2')):
        path=traj[a];choice=arc['choice'][a];proposal=arc['proposal'][a]
        d,m,t=np.indices(choice.shape).reshape(3,-1)
        c=arc['cost'][a].reshape(-1,6,4,2)
        active=c[:,0].any((1,2))
        assert (c[~active,1:]==-1).all() and (c[active]>=0).all() and (c[:,0]>=0).all()
        agg=c.sum(2)
        valid=(agg<=agg[:,:1]).all(-1)&(agg>=0).all(-1)
        pp=np.where(valid,agg.sum(-1),1000).argmin(-1)
        np.testing.assert_array_equal(proposal.ravel(),pp)
        delta=c[np.arange(len(pp)),pp]-c[:,0]
        votes=((delta<=0).all(-1)&(delta<0).any(-1)).sum(1)
        gain=-delta.sum((1,2))
        accept=(votes>=2) if a==0 else (gain>=2)
        np.testing.assert_array_equal(choice.ravel(),np.where(accept,pp,0))
        previous=np.maximum(t-1,0)
        q=np.where((t==0)[:,None],logged[d,0],path[d,m,previous])
        old=np.where((t==0)[:,None],zone[d,0],air[choice[d,m,previous],d,previous])
        now=air[choice.ravel(),d,t]
        pred=evaluator.step(q,exo[d,t],now,old,m)
        np.testing.assert_allclose(path.reshape(-1,5),np.maximum(0,logged[d,t+1]+(pred-fact[d,m,t])),rtol=0,atol=1e-10)
        # Compare the original P4 proposal at all states before the first different action.
        agree=choice==p4['choice'][0]
        prefix=np.concatenate([np.ones_like(agree[:,:,:1]),np.logical_and.accumulate(agree,axis=2)[:,:,:-1]],axis=2)
        np.testing.assert_array_equal(proposal[prefix],p4['choice'][0][prefix])
        np.testing.assert_array_equal(agg.reshape(*choice.shape,6,2)[prefix][...,0,:],p4['costs'][0][prefix][...,0,:])
        gen=np.random.default_rng(316+a)
        ix=np.unique(np.concatenate([gen.choice(g,min(len(g),24),replace=False) for g in
            [np.arange(len(d)),np.flatnonzero(pp),np.flatnonzero(choice),np.flatnonzero(t>=92)]]))
        avail=np.array([[j for j in range(5) if j!=held] for held in m[ix]])
        for command in range(6):
            for slot in range(4):
                member=avail[:,slot]
                st=q[ix];prev=old[ix]
                count=np.zeros((len(ix),2),int)
                for k in range(4):
                    f=air[command if k==0 else 0,d[ix],t[ix]]
                    st=planner.step(st,exo[d[ix],t[ix]],f,prev,member)
                    count+=np.c_[st[:,0]>4,(st[:,2:]>2).any(-1)]*(t[ix]+k<95)[:,None]
                    prev=f
                keep=active[ix] if command else np.ones(len(ix),bool)
                np.testing.assert_array_equal(count[keep],c[ix[keep],command,slot])
        print(name,label,'sample',len(ix),'P4 matched history',prefix.sum(),'proposals',(pp!=0).sum(),
              'accepted',np.count_nonzero(choice),'both',np.sum((pp>0)&(votes>=2)&(gain>=2)),
              'only votes',np.sum((votes>=2)&(gain<2)),'only gain',np.sum((votes<2)&(gain>=2)))
    metrics={}
    for arm,path in zip(('V2','G2','P4','L','U'),[*traj,p4['states'][0],*base['states'][:2]]):
        mins=15*np.stack([(path[...,0]>4).sum(2),(path[...,2:]>2).any(-1).sum(2)],axis=2).mean(1)
        metrics[arm]=mins
        rows=daily.loc[name,arm].loc[days]
        np.testing.assert_allclose(rows[['nh4','max_do']],mins)
        np.testing.assert_allclose(rows.air,zone[:,:95].sum((1,2))*.25*(1 if arm=='L' else .982))
    for r in effects[effects.model==name].itertuples():
        v=(metrics[r.arm]-metrics[r.base])[:,int(r.metric=='max_do')]
        np.testing.assert_allclose([r.delta,r.lo,r.hi],[v.mean(),*np.quantile(v[draw].mean(1),[.025,.975])],atol=1e-10)
print('All 85,500 transitions, 450 daily rows and 28 contrasts passed.')
