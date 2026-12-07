"""Rebuild actions, state transitions, paired intervals and expected shadow counts."""
import numpy as np
import pandas as pd
from run import out,root,models,Dynamics

daily=pd.read_csv(out/'daily.csv')
effects=pd.read_csv(out/'effects.csv')
shadow=pd.read_csv(out/'shadow.csv')
assert (len(daily),len(effects),len(shadow))==(180,20,90)
z=np.load(root/'e1287/inputs.npz')
exo,raw,logged,blocks=[z[k] for k in ('exo','zone','state','blocks')]
rng=np.random.default_rng(0)
draw=np.column_stack([rng.choice(np.flatnonzero(blocks==k),(3000,(blocks==k).sum())) for k in np.unique(blocks)])
schedule=np.random.default_rng(311).uniform(size=(45,95))<.18
for name in models:
    arch=np.load(out/f'{name}.npz')
    earlier=np.load(root/f'e1310/{name}.npz')
    base=np.load(root/f'e1302/{name}.npz')
    factual=np.load(root/f'e1287/{name}.npz')['factual']
    evaluator=Dynamics(models[name])
    planner=Dynamics(models['mapped'])
    q,cmd,prop,gain=[arch[k] for k in ('states','choice','proposal','gain')]
    np.testing.assert_array_equal(arch['schedule'],schedule)
    first=np.broadcast_to(logged[None,:,None,:1],q[:,:,:,:1].shape)
    before=np.concatenate((first,q[...,:-1,:]),axis=3)
    np.testing.assert_array_equal(np.isfinite(gain),before[...,0]<=4)
    np.testing.assert_array_equal(cmd[0],np.where(gain[0]>.01,prop[0],0))
    np.testing.assert_array_equal(cmd[1],np.where(schedule[:,None],prop[1],0))
    aa,d,m,t=np.indices(cmd.shape).reshape(4,-1)
    # Build menu independently from the four fixed-flow baselines and the logged rates.
    book=list(base['flows'][2:4])
    for j in (2,3,4):
        v=raw[:,:95].copy()
        v[...,j]=0
        total=v.sum(-1)
        cut=.018*np.minimum(raw[:,:95,j],total)
        adj=v*np.divide(cut,total,out=np.zeros_like(cut),where=total>0)[...,None]
        adj[...,j]=-cut
        book.append(.982*raw[:,:95]+adj)
    book=np.stack(book)
    flow=book[cmd.flatten(),d,t].reshape(*cmd.shape,5)
    old=np.concatenate((np.broadcast_to(raw[None,:,None,:1],flow[:,:,:,:1].shape),flow[...,:-1,:]),axis=3)
    prev=before.reshape(-1,5)
    old=old.reshape(-1,5)
    nxt=evaluator.step(prev,exo[d,t],flow.reshape(-1,5),old,m)
    np.testing.assert_allclose(np.maximum(0,logged[d,t+1]+(nxt-factual[d,m,t])),q.reshape(-1,5),rtol=0,atol=1e-10)
    sample=np.random.default_rng(19).choice(np.flatnonzero(np.isfinite(gain.flatten())),200,replace=False)
    estimates=[]
    for k in range(5):
        vals=np.stack([planner.step(prev[sample],exo[d[sample],t[sample]],book[k,d[sample],t[sample]],
                                    old[sample],np.full(len(sample),i)) for i in range(5)],axis=1)
        held=vals[np.arange(5)[None,:]!=m[sample,None]].reshape(len(sample),4,5)
        estimates.append(np.c_[held[...,0].mean(1),held[...,2:].max(-1).mean(1)])
    scores=np.stack(estimates,axis=1)
    ok=scores[...,0]<=scores[:,:1,0]
    picks=np.argmin(np.where(ok,scores[...,1],np.inf),axis=1)
    np.testing.assert_array_equal(picks,prop.flatten()[sample])
    np.testing.assert_allclose(gain.flatten()[sample],scores[:,0,1]-scores[np.arange(len(sample)),picks,1],rtol=0,atol=1e-12)
    outcome={}
    for label,path in zip('TBLUHA',[*q,*base['states'][:3],earlier['states'][0]]):
        outcome[label]=np.stack([(path[...,0]>4).sum((1,2)),(path[...,2:].max(-1)>2).sum((1,2))],axis=1)*3
    for b in 'LUBAH':
        delta=outcome['T']-outcome[b]
        table=effects[(effects.model==name)&(effects.base==b)].set_index('metric')
        for j,k in enumerate(('nh4','max_do')):
            np.testing.assert_allclose(table.loc[k,['delta','lo','hi']].astype(float),
                [delta[:,j].mean(),*np.quantile(delta[draw,j].mean(1),[.025,.975])],atol=1e-10)
    for a,label in enumerate('TB'):
        rows=daily[(daily.model==name)&(daily.arm==label)]
        np.testing.assert_array_equal(rows.day,arch['days'])
        np.testing.assert_allclose(rows[['nh4','max_do']],outcome[label],rtol=0,atol=1e-10)
        np.testing.assert_array_equal(rows.non_h,(cmd[a]!=0).sum((1,2)))
        np.testing.assert_allclose(rows.iloc[:,-5:],flow[a].sum((1,2))*.05)
    menu_state=[earlier['states'][3],*np.load(root/f'e1308/{name}.npz')['shadow']]
    high=np.stack([s[...,2:].max(-1)>2 for s in menu_state])
    archive_scores=earlier['scores'][3]
    for d_id,date in enumerate(arch['days']):
        sums=np.zeros(6)
        for member in range(5):
            c=earlier['choices'][3,d_id,member]
            times=np.flatnonzero(c!=0)
            scores=archive_scores[d_id,member,times]
            accept=scores[:,0,1]-scores[np.arange(len(times)),c[times],1]>.01
            expected=accept.mean() if len(times) else 0
            old_hi=high[0,d_id,member,times]
            new_hi=high[c[times],d_id,member,times]
            p=old_hi&~new_hi
            i=new_hi&~old_hi
            sums+=[len(times),accept.sum(),p[accept].sum(),i[accept].sum(),expected*p.sum(),expected*i.sum()]
        row=shadow[(shadow.model==name)&(shadow.day==date)]
        np.testing.assert_allclose(sums,row.iloc[0,2:].astype(float),atol=1e-10)
    print(name,'42,750 transitions, command gates, 200 ensemble decisions, daily records, 10 intervals and 45 matched shadow rows verified')
