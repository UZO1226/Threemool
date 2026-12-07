"""Independent checks of disjoint folds, selected actions, replay and quotas."""
import numpy as np
import pandas as pd
from sensor import out,root,models,Dynamics

daily=pd.read_csv(out/'daily.csv')
effects=pd.read_csv(out/'effects.csv')
shadow=pd.read_csv(out/'shadow.csv')
calibration=pd.read_csv(out/'calibration.csv')
assert (len(daily),len(effects),len(shadow),len(calibration))==(450,18,90,12)
with np.load(root/'e1287/inputs.npz') as z:
    days,blocks,raw,logged,exo=[z[k] for k in ('days','blocks','zone','state','exo')]
with np.load(root/'e1311/mapped.npz') as z:
    src=z['states'][0]; src_prop=z['proposal'][0]; src_act=z['choice'][0]
initial=np.broadcast_to(logged[:,None,:1,:],src[:,:,:1].shape)
source_do=np.concatenate((initial,src[:,:,:-1]),axis=2)[...,2:].max(-1)
rng=np.random.default_rng(0)
draw=np.column_stack([rng.choice(np.where(blocks==b)[0],(3000,(blocks==b).sum())) for b in sorted(set(blocks))])
for name in models:
    with np.load(out/f'{name}.npz') as z:
        q,c,p,cut,counts=[z[k] for k in ('states','choice','proposal','cutoff','counts')]
        np.testing.assert_array_equal(z['days'],days)
        np.testing.assert_array_equal(z['blocks'],blocks)
    for d in range(len(days)):
        for code in range(1,5):
            mask=(src_prop==code)&(blocks!=blocks[d])[:,None,None]
            n=mask.sum()
            k=(src_act[mask]==code).sum()
            boundary=(np.inf if not k else -np.inf if k==n else np.partition(source_do[mask],n-k)[n-k])
            assert boundary==cut[d,code]
            np.testing.assert_array_equal(counts[d,code],[n,k])
            row=calibration[(calibration.block==blocks[d])&(calibration.code==code)].iloc[0]
            np.testing.assert_allclose(row[['proposals','accepted','cutoff']],[n,k,boundary])
    pre=np.concatenate([initial,q[:,:,:-1]],axis=2)
    d,m,t=np.indices(c.shape).reshape(3,-1)
    cur=pre.reshape(-1,5)
    assert (p[pre[...,0]>4]==0).all()
    want=np.where(cur[:,2:].max(1)>=cut[d,p.flatten()],p.flatten(),0)
    np.testing.assert_array_equal(want,c.flatten())
    with np.load(root/f'e1302/{name}.npz') as z: h,r=z['flows'][2:4]; base=z['states'][:3]
    air=[h,r]
    for j in range(2,5):
        v=raw[:,:95].copy()
        v[...,j]=0
        rest=v.sum(-1)
        shift=.018*np.minimum(raw[:,:95,j],rest)
        v=v*np.divide(shift,rest,out=np.zeros_like(rest),where=rest>0)[...,None]
        v[...,j]=-shift
        air.append(.982*raw[:,:95]+v)
    air=np.stack(air)
    act=air[c.flatten(),d,t]
    np.testing.assert_allclose(act.sum(-1),raw[d,t].sum(-1)*.982,rtol=1e-13)
    assert ((act>=raw[d,t]*.964-1e-9)&(act<=raw[d,t]+1e-9)).all()
    prev=np.where((t>0)[:,None],air[c[d,m,np.maximum(t-1,0)],d,np.maximum(t-1,0)],raw[d,0])
    with np.load(root/f'e1287/{name}.npz') as z: factual=z['factual']
    nxt=Dynamics(models[name]).step(cur,exo[d,t],act,prev,m)
    np.testing.assert_allclose(np.maximum(0,logged[d,t+1]+(nxt-factual[d,m,t])),q.reshape(-1,5),rtol=0,atol=1e-10)
    planner=Dynamics(models['mapped'])
    ix=np.random.default_rng(1312).choice(np.where(cur[:,0]<=4)[0],180,replace=False)
    forecasts=[]
    for action in range(5):
        est=np.stack([planner.step(cur[ix],exo[d[ix],t[ix]],air[action,d[ix],t[ix]],prev[ix],np.full(len(ix),j))
                      for j in range(5)],axis=1)
        remaining=est[np.arange(5)[None,:]!=m[ix,None]].reshape(len(ix),4,5)
        forecasts.append(np.c_[remaining[...,0].mean(1),remaining[...,2:].max(-1).mean(1)])
    sc=np.stack(forecasts,axis=1)
    code=np.where(sc[...,0]<=sc[:,:1,0],sc[...,1],np.inf).argmin(1)
    np.testing.assert_array_equal(code,p.flatten()[ix])
    with np.load(root/f'e1311/{name}.npz') as z: gain_path=z['states'][0]
    metrics={}
    for label,path in zip('DLUHT',[q,*base,gain_path]):
        v=15*np.stack([(path[...,0]>4).sum(2),(path[...,2:]>2).any(-1).sum(2)],axis=-1).mean(1)
        metrics[label]=v
        rows=daily[(daily.model==name)&(daily.arm==label)]
        np.testing.assert_array_equal(rows.day,days)
        np.testing.assert_allclose(rows[['nh4','max_do']],v,atol=1e-10)
        np.testing.assert_allclose(rows.air,.25*raw[:,:95].sum((1,2))*(1 if label=='L' else .982))
    with np.load(root/f'e1310/{name}.npz') as z:
        x=z['states'][3]; c0=z['choices'][3]; score=z['scores'][3]
    high=np.concatenate((x[None],np.load(root/f'e1308/{name}.npz')['shadow']))[...,2:].max(-1)>2
    do=np.concatenate((initial,x[:,:,:-1]),axis=2)[...,2:].max(-1)
    net=[]
    for d,date in enumerate(days):
        tot=np.zeros(7,int)
        for m in range(5):
            for code in range(1,5):
                times=np.flatnonzero(c0[d,m]==code).tolist()
                kept={i for i in times if score[d,m,i,0,1]-score[d,m,i,code,1]>.01}
                ranked=set(sorted(times,key=lambda i:(-do[d,m,i],i))[:len(kept)])
                hits=[]
                for selected in (kept,ranked):
                    hit=sum(bool(high[0,d,m,i] and not high[code,d,m,i]) for i in selected)
                    miss=sum(bool(not high[0,d,m,i] and high[code,d,m,i]) for i in selected)
                    hits.extend((hit,miss))
                tot+=[len(kept),len(ranked),len(kept&ranked),*hits]
        row=shadow[(shadow.model==name)&(shadow.day==date)].iloc[0,2:]
        np.testing.assert_array_equal(row.astype(int),tot)
        net.append((tot[3]-tot[4]-tot[5]+tot[6])/5)
    for row in effects[effects.model==name].itertuples():
        v=np.array(net) if row.base=='rank' else (metrics[row.arm]-metrics[row.base])[:,int(row.metric=='max_do')]
        np.testing.assert_allclose([row.delta,row.lo,row.hi],[v.mean(),*np.percentile(v[draw].mean(1),[2.5,97.5])],atol=1e-10)
    print(name,'21,375 transitions, 180 ensemble proposals, all cutoffs, air, daily endpoints, quotas, 9 intervals passed')
