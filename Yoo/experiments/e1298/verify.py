"""Audit the randomization support and independently aggregate daily threshold counts."""
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e30'))
from darrow_env import Dynamics

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.environ.get('E1298_OUT',root/'e1298'))
effects=pd.read_csv(out/'effects.csv').set_index(['model','arm','metric'])
daily=pd.read_csv(out/'daily.csv').set_index(['model','arm','metric','day']).sort_index()
replicas=pd.read_csv(out/'replicas.csv').set_index(['model','arm','metric','rep']).sort_index()
assert len(effects)==12 and len(daily)==540 and len(replicas)==96
with np.load(root/'e1287/inputs.npz') as z:
    days,blocks,zone,state,exo=[z[k] for k in ('days','blocks','zone','state','exo')]
support=[]
for model,model_file in [('legacy','e30/prepared/surrogate.pkl'),('mapped','e35/zone_fix/corrected_surrogate.pkl')]:
    with np.load(root/f'e1297/{model}.npz') as z:
        slots=z['slots'][0]
        observed=z['quality'][0]
    dyn=Dynamics(root/model_file)
    with np.load(root/f'e1287/{model}.npz') as z:
        factual=z['factual']
    entries=[]
    for rep in range(8):
        with np.load(out/f'{model}-{rep}.npz') as z:
            np.testing.assert_array_equal(z['days'], days)
            null,counts=z['slots'],z['counts']
        if model=='mapped':
            with np.load(out/f'legacy-{rep}.npz') as z:
                np.testing.assert_array_equal(null,z['slots'])
        fixed=np.arange(95)==slots
        np.testing.assert_array_equal(null==np.arange(95),fixed)
        choices=[]
        for t in range(0,95,4):
            target=null[...,t:t+4]
            span=np.arange(t,t+target.shape[-1])
            np.testing.assert_array_equal(np.sort(target,axis=-1),np.broadcast_to(span,target.shape))
            choices.append((~fixed[...,t:t+4]).sum(-1)>=3)
        if model=='legacy':
            for a,arm in enumerate(('none','shield','risk')):
                support.append((arm,rep,np.stack(choices)[...,a,:,:,:].mean(),np.mean(null[a]!=slots[a])))
        # For three trajectories per replica, reconstruct concentrations from scalar model components.
        for a in range(3):
            seed=(a+rep)%5
            d=(7*rep+a)%len(days)
            m=(3*a+rep)%5
            sample=state[d,0].copy()
            last=zone[d,0]
            hits=np.zeros(2)
            for t,k in enumerate(null[a,seed,d,m]):
                flow=zone[d,k]
                x=np.r_[sample,exo[d,t],flow/1000,last/1000][None,:]
                update=np.array([tree.predict(x)[0] for tree in dyn.models[m]])
                pred=np.clip(sample+update,0,dyn.hi)
                sample=np.maximum(0,state[d,t+1]+(pred-factual[d,m,t]))
                hits+=[sample[0]>4,sample[2:].max()>2]
                last=flow
            np.testing.assert_array_equal(hits,counts[a,seed,d,m])
        entries.append(counts)
    all_counts=np.stack(entries)
    rng=np.random.default_rng(0)
    draw=np.column_stack([rng.choice(ix,(3000,len(ix))) for b in sorted(set(blocks))
                          for ix in [np.where(blocks==b)[0]]])
    for a,arm in enumerate(('none','shield','risk')):
        for j,key in enumerate(('nh4','max_do')):
            actual=15*np.count_nonzero(observed[a,...,j]>(4,2)[j],axis=(0,2,3))/25
            controls=15*all_counts[:,a,...,j].astype(float).sum(axis=(1,3))/25
            dif=actual-controls.mean(0)
            basis=(actual-controls).mean(1)
            np.testing.assert_allclose(replicas.loc[model,arm,key].loc[range(8),'difference'],basis,atol=1e-10)
            np.testing.assert_allclose(daily.loc[model,arm,key].loc[days,['policy','random','difference']],
                                       np.c_[actual,controls.mean(0),dif],atol=1e-10)
            expected=[actual.mean(),controls.mean(),dif.mean(),*np.percentile(dif[draw].mean(1),[2.5,97.5]),
                      basis.std(ddof=1)/np.sqrt(8)]
            np.testing.assert_allclose(effects.loc[model,arm,key],expected,atol=1e-10)
tab=pd.DataFrame(support,columns=['arm','rep','choice_blocks','changed_slots'])
tab.to_csv(out/'support.csv',index=False,mode='x')
print(tab.groupby('arm')[['choice_blocks','changed_slots']].mean())
print('16 replay files, all fixed sets, hourly assignments, 48 scalar trajectories, 540 daily and 96 replica rows, 12 contrasts verified.')
