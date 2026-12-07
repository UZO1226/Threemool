"""Check state alignment, all choices, daily counts, exposure, and paired intervals."""
import numpy as np
import pandas as pd
from fixed_control import root,out,Dynamics,models

daily=pd.read_csv(out/'daily.csv').set_index(['model','rate','arm','day']).sort_index()
effects=pd.read_csv(out/'effects.csv').set_index(['model','rate','reference']).sort_index()
exposure=pd.read_csv(out/'exposure.csv').set_index(['model','rate'])
gates=pd.read_csv(out/'gates.csv').set_index('model')
with np.load(root/'e1287/inputs.npz') as z:
    zone,obs,exo,days,blocks=[z[k] for k in ('zone','state','exo','days','blocks')]
zone=zone[:,:95]
base=.982*zone
rng=np.random.default_rng(0)
groups=[np.flatnonzero(blocks==b) for b in sorted(set(blocks))]
draws=np.column_stack([rng.choice(g,(3000,len(g))) for g in groups])
weights=np.stack([np.bincount(draw,minlength=45) for draw in draws])/45
for model in ('legacy','mapped'):
    engine=Dynamics(models[model])
    with np.load(out/f'{model}.npz') as z:
        paths,flows=z['states'],z['flows']
        np.testing.assert_array_equal(z['days'],days)
        np.testing.assert_array_equal(z['blocks'],blocks)
    with np.load(root/'e1288'/f'{model}.npz') as z:
        u=z['states'][0]
    assert paths.shape==flows.shape==(2,2,45,5,95,5) and np.isfinite(paths).all()
    exp=[]
    for k,rate in enumerate((.0022,.01)):
        amount=np.minimum(base.sum(-1)*rate,.08*np.min(zone[:,:,2:],axis=-1))
        for j,arm in enumerate(('fixed','rank')):
            q=paths[k,j]
            start=np.broadcast_to(obs[:,None,:1,2:],(45,5,1,3))
            prev=np.concatenate((start,q[:,:,:-1,2:]),axis=2)
            # First tied index agrees with the intended deterministic ordering.
            donor=2+np.argmax(prev,-1)
            recv=2+np.argmin(prev,-1)
            tied=donor==recv
            donor[tied]=4
            recv[tied]=3
            if j==0: donor.fill(4); recv.fill(3)
            for c in range(5):
                expected=base[:,None,:,c]+amount[:,None]*((recv==c).astype(int)-(donor==c))
                np.testing.assert_allclose(flows[k,j,...,c],expected,atol=1e-10,rtol=0)
            for d,m,t in [(0,1,0),(22,2,33),(44,4,88)]:
                def scalar(state,air,last):
                    vec=np.r_[state,exo[d,t],air/1000,last/1000][None]
                    return np.clip(state+np.array([f.predict(vec)[0] for f in engine.models[m]]),0,engine.hi)
                ref=scalar(obs[d,t],zone[d,t],zone[d,max(0,t-1)])
                hat=scalar(q[d,m,t-1] if t else obs[d,0],flows[k,j,d,m,t],flows[k,j,d,m,t-1] if t else zone[d,0])
                np.testing.assert_allclose(q[d,m,t],np.maximum(0,obs[d,t+1]+(hat-ref)),rtol=0,atol=1e-9)
        delta=flows[k,1]-flows[k,0]
        xp=[100*amount.sum()/base.sum(),100*(abs(delta).max(-1)>1e-8).mean(),100*(abs(amount-rate*base.sum(-1))<=1e-9).mean()]
        np.testing.assert_allclose(exposure.loc[(model,rate)],xp,atol=1e-9)
        exp.append(xp[0])
        for arm,q in [('fixed',paths[k,0]),('rank',paths[k,1]),('uniform',u),('logged',np.repeat(obs[:,None,1:96],5,axis=1))]:
            n=3*(q[...,0]>4).sum((1,2))
            v=3*(q[...,2:]>2).any(-1).sum((1,2))
            np.testing.assert_allclose(daily.loc[(model,rate,arm)].loc[days],np.stack((n,v),axis=1))
        for ref in ('fixed','uniform','logged'):
            diff=(daily.loc[(model,rate,'rank')]-daily.loc[(model,rate,ref)]).loc[days]
            row=effects.loc[(model,rate,ref)]
            for name in ('nh','do'):
                a=diff[name]
                np.testing.assert_allclose(row[[name,name+'_lo',name+'_hi']],[a.mean(),*np.quantile(weights@a,[.025,.975])],atol=1e-10)
    r=effects.loc[(model,.01,'fixed')]
    np.testing.assert_allclose(gates.loc[model,'factor'],exp[1]/exp[0])
    assert gates.loc[model,'passed']==(exp[1]>=3*exp[0] and r.do_hi<0 and r.nh<=0)
    print(model,'all allocations, 360 daily rows, 12 scalar transitions, six paired comparisons and primary gate verified')
