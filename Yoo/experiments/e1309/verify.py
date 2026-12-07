"""Audit recorded doses, model inputs, aggregated responses and sampled date intervals."""
from pathlib import Path
import os
import pickle
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.getenv('E1309_OUT',root/'e1309'))
daily=pd.read_csv(out/'daily.csv').set_index(['model','sensor','day']).sort_index()
events=pd.read_csv(out/'events.csv').set_index(['model','sensor','day','metric']).sort_index()
effects=pd.read_csv(out/'effects.csv').set_index(['model','metric']).sort_index()
assert (len(daily),len(events),len(effects))==(270,540,4)
with np.load(root/'e1287/inputs.npz') as z:
    days,blocks,state,exo,raw=[z[k] for k in ['days','blocks','state','exo','zone']]
for name,file in [('legacy','e30/prepared/surrogate.pkl'),('mapped','e35/zone_fix/corrected_surrogate.pkl')]:
    with (root/file).open('rb') as f: fit=pickle.load(f)
    with np.load(root/f'e1287/{name}.npz') as z: factual=z['factual']
    with np.load(root/f'e1307/{name}.npz') as z: x=z['states'][0]
    with np.load(root/f'e1302/{name}.npz') as z: h,r=z['flows'][2:4]
    with np.load(out/f'{name}.npz') as z:
        q,air,dose,eligible=[z[k] for k in ['states','flows','dose','eligible']]
        np.testing.assert_array_equal(z['days'],days)
        np.testing.assert_array_equal(z['blocks'],blocks)
        assert list(z['arms'])==['U','B','C1','C2','C3']
    for d,date in enumerate(days):
        init=np.broadcast_to(state[d,0],(5,1,5))
        cur=np.concatenate((init,x[d,:,:-1]),axis=1)
        m=(cur[...,0]<=4)&~(cur[...,2:]>2).any(-1)
        np.testing.assert_array_equal(m,eligible[d])
        now=raw[d,:95]
        expected=.018*np.min(np.column_stack((now[:,:2].sum(1),now[:,2:])),axis=1)
        np.testing.assert_array_equal(expected,dose[d])
        m=m&(expected>0)
        n=m.sum()
        front=now[:,:2].sum(1)
        fraction=np.divide(now[:,:2],front[:,None],out=np.zeros_like(now[:,:2]),where=front[:,None]>0)
        base=.982*now
        np.testing.assert_array_equal(air[0,d],base)
        base[:,:2]+=fraction*expected[:,None]
        np.testing.assert_allclose(air[1,d],base,rtol=0,atol=1e-10)
        for j in (2,3,4):
            cmd=base.copy()
            cmd[:,j]-=expected
            np.testing.assert_allclose(air[j,d],cmd,rtol=0,atol=1e-10)
            a=q[j,d,...,j][m];b=q[1,d,...,j][m];u=q[0,d,...,j][m]
            dv=a-b
            vals=[n,dv.mean(),abs(dv).mean(),100*(a==b).mean(),100*(a>b).mean(),(a-u).mean()] if n else [0,*[np.nan]*5]
            np.testing.assert_allclose(vals,daily.loc[name,j-1,date],atol=1e-10,rtol=0,equal_nan=True)
            for metric in ['do','nh4']:
                def high(path):return (path[...,2:]>2).any(-1) if metric=='do' else path[...,0]>4
                old,new=high(q[0,d])[m],high(q[j,d])[m]
                np.testing.assert_array_equal(events.loc[name,j-1,date,metric],[n,old.sum(),(old&~new).sum(),(~old&new).sum()])
        if d in (0,16,44):
            member=d%5
            for t in (0,1,27,59,94):
                prev=raw[d,0]
                if t:
                    past=cur[member,t-1]
                    prev=(r if past[0]<=4 and max(past[2:])>2 else h)[d,t-1]
                for a in range(5):
                    features=np.r_[cur[member,t],exo[d,t],air[a,d,t]/1000,prev/1000][None]
                    pred=np.clip(cur[member,t]+[tree.predict(features)[0] for tree in fit['models'][member]],0,fit['hi'])
                    nxt=np.maximum(0,state[d,t+1]+(pred-factual[d,member,t]))
                    np.testing.assert_allclose(q[a,d,member,t],nxt,rtol=0,atol=1e-10)
    idx=np.flatnonzero(daily.loc[(name,2),'eligible'].loc[days].to_numpy()>0)
    rng=np.random.default_rng(0)
    draws=np.column_stack([rng.choice(g,(3000,len(g))) for k in sorted(set(blocks[idx])) for g in [idx[blocks[idx]==k]]])
    for metric,col in [('abs_mg_l','abs'),('flat_pct','flat_pct')]:
        diff=(daily.loc[(name,3),col]-daily.loc[(name,2),col]).loc[days].to_numpy()
        np.testing.assert_allclose([diff[idx].mean(),*np.quantile(diff[draws].mean(1),[.025,.975])],effects.loc[name,metric],rtol=0,atol=1e-10)
print('Verified all flow schedules, eligibility, 270 date rows, 540 event rows, 4 paired intervals, and 150 individual tree transitions.')
