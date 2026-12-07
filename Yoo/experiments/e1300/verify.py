"""Rebuild block eligibility from original commands, then recompute paired contrasts."""
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e30'))
from darrow_env import Dynamics

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.environ.get('E1300_OUT',root/'e1300'))
with np.load(root/'e1287/inputs.npz') as z:
    days,blocks,zone,state,exo=[z[k] for k in ('days','blocks','zone','state','exo')]
assert len(set(days))==45
def commands(arm,seed):
    with np.load(root/f'e155/main/log_train_v11_fcsrl_s{seed}_{arm}_1000.npz') as z:
        lookup={k:i for i,k in enumerate(zip(z['day'],z['member']))}
        ix=[lookup[d,m] for d in days for m in range(5)]
        return tuple(z[k][ix].reshape(45,5,95) for k in ('air','used'))

with np.load(out/'legacy.npz') as z:
    slots,tags=z['slots'],z['tags']
for seed in range(5):
    alone,_=commands('none',seed)
    shield,used=commands('shield',seed)
    for d in range(45):
        v=zone[d].sum(-1)
        for m in range(5):
            for t in range(0,95,4):
                group=list(range(t,min(t+4,95)))
                source=sorted(group,key=lambda k:(v[k],k))
                orders=[]
                for rates in (alone,shield):
                    targets=sorted(group,key=lambda k:(rates[d,m,k],v[k],k))
                    mapping=dict(zip(targets,source))
                    orders.append([mapping[k] for k in group])
                base,alt=orders
                changed_set=any((b==k)!=(s==k) for b,s,k in zip(base,alt,group))
                target=changed_set and bool(used[d,m,group].any())
                assert target==tags[seed,d,m,t//4]
                for arm,expected in enumerate((base,alt if target else base,base if target else alt,alt)):
                    assert list(slots[arm,seed,d,m,group])==expected
assert tags.sum()==5010

summary=pd.read_csv(out/'effects.csv').set_index(['model','contrast','metric'])
daily=pd.read_csv(out/'daily.csv').set_index(['model','arm','day']).sort_index()
support=pd.read_csv(out/'support.csv').set_index('day')
assert len(summary)==24 and len(daily)==360 and len(support)==45
for d,day in enumerate(days):
    expected=[tags[:,d].sum(),tags[:,d].size,(slots[1,:,d]!=slots[0,:,d]).sum(),slots[0,:,d].size]
    np.testing.assert_array_equal(support.loc[day],expected)
for model,path in [('legacy','e30/prepared/surrogate.pkl'),('mapped','e35/zone_fix/corrected_surrogate.pkl')]:
    with np.load(out/f'{model}.npz') as z:
        q=z['quality']
        np.testing.assert_array_equal(z['tags'],tags)
        np.testing.assert_array_equal(z['slots'],slots)
    with np.load(root/f'e1287/{model}.npz') as z: factual=z['factual']
    dyn=Dynamics(root/path)
    totals=[]
    for a,arm in enumerate(('base','target','remainder','full')):
        val=np.stack([15*np.count_nonzero(q[a,...,j]>cut,axis=(0,2,3))/25 for j,cut in enumerate((4,2))],axis=1)
        np.testing.assert_allclose(daily.loc[model,arm].loc[days],val)
        totals.append(val)
        # Rebuild one complete trajectory per arm with component-level predictors.
        seed,m=a,a
        d=(9*a+2)%45
        prior=zone[d,0]
        s=state[d,0].copy()
        for t,k in enumerate(slots[a,seed,d,m]):
            air=zone[d,k]
            x=np.r_[s,exo[d,t],air/1000,prior/1000][None,:]
            pred=np.clip(s+[tree.predict(x)[0] for tree in dyn.models[m]],0,dyn.hi)
            s=np.maximum(0,state[d,t+1]+(pred-factual[d,m,t]))
            np.testing.assert_allclose([s[0],s[2:].max()],q[a,seed,d,m,t],atol=1e-10,rtol=0)
            prior=air
    rng=np.random.default_rng(0)
    idx=np.column_stack([rng.choice(ix,(3000,len(ix))) for b in sorted(set(blocks)) for ix in [np.where(blocks==b)[0]]])
    base,i,n,both=totals
    for name,delta in [('target_on_base',i-base),('remainder_on_base',n-base),('target_on_remainder',both-n),
                       ('remainder_on_target',both-i),('full_on_base',both-base),('interaction',(both-i)-(n-base))]:
        ci=np.percentile(delta[idx].mean(1),[2.5,97.5],axis=0)
        for j,k in enumerate(('nh4','max_do')):
            np.testing.assert_allclose(summary.loc[model,name,k],[delta[:,j].mean(),*ci[:,j],(np.abs(delta[:,j])<1e-10).sum()],atol=1e-10)
print('10 raw logs, all block tags and four schedules, eight scalar trajectories, 360 daily rows and 24 contrasts verified.')
print(support.sum())
