"""Rebuild the selected sets, forecast transitions and paired summaries independently."""
import numpy as np
import pandas as pd
from transfer import out,root,models,Dynamics,labels,sources

chosen = np.load(out/'selection.npz')
inputs = np.load(root/'e1287/inputs.npz')
obs,exo,zone,days,blocks = [inputs[k] for k in ('state','exo','zone','days','blocks')]
daily = pd.read_csv(out/'daily.csv').set_index(['source','evaluator','date','arm']).sort_index()
effects = pd.read_csv(out/'effects.csv')
events = pd.read_csv(out/'selected.csv').set_index(['source','evaluator','date','member']).sort_index()
volumes = pd.read_csv(out/'volumes.csv').set_index(['source','evaluator','arm'])
assert len(daily)==720 and len(effects)==32 and len(volumes)==16
rng=np.random.default_rng(0)
ix=np.column_stack([rng.choice(g,(3000,len(g))) for b in np.unique(blocks) for g in [np.flatnonzero(blocks==b)]])
d,m,t=np.indices((45,5,95)).reshape(3,-1)
all_selected=0
for si,source in enumerate(sources):
    archive=np.load(root/f'e1319/{source}.npz')
    schedules=archive['flows'][:-1]
    st=archive['states'][:-1]
    def count(a):
        return np.stack([(a[...,0]>4).sum(-1),(a[...,2:]>2).any(-1).sum(-1)],axis=-1)*15
    costs=count(st)
    picks=np.zeros((45,5),int)
    ties=np.zeros((11,45,5),bool)
    for i,j in np.ndindex(45,5):
        base=costs[0,i,j]
        options=sorted((int(nh),int(do),k) for k,(nh,do) in enumerate(costs[:,i,j])
                       if k>=2 and nh<base[0] and do<=base[1])
        if options:
            nh,do,k=options[0]
            picks[i,j]=k
            for v,w,k in options:
                ties[k,i,j]=(v,w)==(nh,do)
    np.testing.assert_array_equal(chosen['chosen'][si],picks)
    np.testing.assert_array_equal(chosen['tied'][si],ties)
    all_selected+=2*np.count_nonzero(picks)
    for evaluator in sources:
        z=np.load(out/f'{evaluator}.npz')
        np.testing.assert_array_equal(z['arms'],labels)
        np.testing.assert_array_equal(z['sources'],sources)
        np.testing.assert_array_equal(z['days'],days)
        np.testing.assert_array_equal(z['blocks'],blocks)
        s=z['states'][si]
        fact=np.load(root/f'e1287/{evaluator}.npz')['factual']
        dyn=Dynamics(models[evaluator])
        with np.load(root/f'e1302/{evaluator}.npz') as base:
            np.testing.assert_array_equal(s[[1,0]],base['states'][:2])
        if source==evaluator: np.testing.assert_array_equal(s,st)
        for k in range(len(labels)):
            state=np.where((t==0)[:,None],obs[d,0],s[k,d,m,np.maximum(0,t-1)])
            prev=np.where((t==0)[:,None],zone[d,0],schedules[k,d,m,np.maximum(0,t-1)])
            pred=dyn.step(state,exo[d,t],schedules[k,d,m,t],prev,m)
            np.testing.assert_allclose(s[k,d,m,t],np.maximum(0,obs[d,t+1]+(pred-fact[d,m,t])),rtol=0,atol=1e-10)
        evaluated=count(s); i,j=np.indices(picks.shape)
        air=schedules.sum(-1).sum(-1)/4
        delta=evaluated-evaluated[0]
        active=np.argwhere(picks!=0)
        for x,y in active:
            k=picks[x,y]
            dn,dd=delta[k,x,y]; alts=delta[ties[:,x,y],x,y]
            helpful=(alts[:,0]<0)&(alts[:,1]<=0)
            expected=[archive['opening'][x,y],int(labels[k]),dn,dd,int(dn<0 and dd<=0),len(alts),helpful.any(),helpful.all()]
            np.testing.assert_array_equal(events.loc[source,evaluator,days[x],y].values,expected)
        for name,idx in [('S',picks),('F',np.where(picks,2,0)),('U',0),('L',1)]:
            volume=air[idx,i,j]
            actual=daily.xs((source,evaluator,name),level=('source','evaluator','arm')).loc[days]
            np.testing.assert_allclose(actual.values,np.column_stack([evaluated[idx,i,j].mean(1),volume.mean(1)]))
            np.testing.assert_allclose(volumes.loc[source,evaluator,name].values,
                [volume.mean(),100*(1-volume.mean()/air[1].mean()),100*np.max(abs(volume/air[0]-1))],atol=1e-10)
        for row in effects[(effects.source==source)&(effects.evaluator==evaluator)].itertuples():
            series=daily.loc[source,evaluator][row.metric].unstack('arm').loc[days]
            v=(series[row.arm]-series[row.base]).values
            np.testing.assert_allclose([row.delta,row.lo,row.hi],[v.mean(),*np.percentile(v[ix].mean(1),[2.5,97.5])],atol=1e-10)
        print(source,evaluator,'235125 transitions, all selections, dates and contrasts passed.',flush=True)
assert len(events)==all_selected
