"""Reconstruct feedback choices, raw outcomes, intervals and individual tree predictions."""
import os
from pathlib import Path
import pickle
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.getenv('E1308_OUT',root/'e1308'))
daily=pd.read_csv(out/'daily.csv').set_index(['model','arm','day']).sort_index()
effects=pd.read_csv(out/'effects.csv').set_index(['model','arm','base','metric']).sort_index()
capacity=pd.read_csv(out/'capacity.csv').set_index(['model','action','day']).sort_index()
assert (len(daily),len(effects),len(capacity))==(450,30,540)
with np.load(root/'e1287/inputs.npz') as z:
    days,blocks,states,exo,zone=[z[k] for k in ('days','blocks','state','exo','zone')]
rng=np.random.default_rng(0)
draws=np.column_stack([rng.choice(np.flatnonzero(blocks==k),(3000,(blocks==k).sum())) for k in sorted(set(blocks))])


def air_at(raw,idx,h,r):
    if idx in (0,1): return (h,r)[idx]
    rest=np.arange(5)!=idx
    total=raw[rest].sum()
    move=.018*min(raw[idx],total)
    air=.982*raw
    air[idx]-=move
    if total>0: air[rest]+=move*(raw[rest]/total)
    return air


def prediction(cur,t,d,m,air,previous):
    features=np.r_[cur,exo[d,t],air/1000,previous/1000][None]
    nxt=np.clip(cur+[tree.predict(features)[0] for tree in fitted['models'][m]],0,fitted['hi'])
    return np.maximum(0,states[d,t+1]+(nxt-factual[d,m,t]))


for name,file in [('legacy','e30/prepared/surrogate.pkl'),('mapped','e35/zone_fix/corrected_surrogate.pkl')]:
    with (root/file).open('rb') as f: fitted=pickle.load(f)
    with np.load(root/f'e1287/{name}.npz') as z: factual=z['factual']
    with np.load(root/f'e1307/{name}.npz') as z: x=z['states'][0]
    with np.load(root/f'e1302/{name}.npz') as z: base=z['states'][:2];h,r=z['flows'][2:4]
    with np.load(out/f'{name}.npz') as z:
        paths=np.concatenate([z['states'],base])
        choices=z['choices'];shadow=z['shadow']
        np.testing.assert_array_equal(z['days'],days)
        np.testing.assert_array_equal(z['blocks'],blocks)
    for d,date in enumerate(days):
        first=np.broadcast_to(states[d,0],(5,1,5))
        def previous(q):return np.concatenate([first,q[:,:-1]],axis=1)
        for a,arm in enumerate('TPFLU'):
            q=paths[a,d]; cur=previous(q); old=previous(cur)
            high=q[...,2:].max(-1)>2
            onsets=high&(cur[...,2:].max(-1)<=2)
            vals=[zone[d,:95].sum()*.25*(1 if arm=='L' else .982),
                  3*(q[...,0]>4).sum(),3*high.sum(),onsets.sum()/5]
            np.testing.assert_allclose(daily.loc[name,arm,date],vals,rtol=0,atol=1e-8)
            if a>=3: continue
            score=cur[...,2:]+np.maximum(0,cur[...,2:]-old[...,2:])
            alarm=(cur[...,0]<=4)&(score.max(-1)>2)
            codes=np.where(alarm,[1,2+score.argmax(-1),4][a],0)
            np.testing.assert_array_equal(choices[a,d],codes)
            if a in (1,2) and d==a:
                m=a
                prev_air=zone[d,0]
                for t in range(95):
                    air=air_at(zone[d,t],codes[m,t],h[d,t],r[d,t])
                    np.testing.assert_allclose(prediction(cur[m,t],t,d,m,air,prev_air),q[m,t],rtol=0,atol=1e-10)
                    prev_air=air
        cur=previous(x[d]); old=previous(cur)
        score=cur[...,2:]+np.maximum(0,cur[...,2:]-old[...,2:])
        elig=(cur[...,0]<=4)&(cur[...,2:].max(-1)<=2)
        base_high=x[d,...,2:].max(-1)>2
        below=(shadow[:,d,...,2:]<=2).all(-1)
        sensor=np.where(score.max(-1)>2,np.choose(score.argmax(-1),below[1:]),~base_high)
        for action,safe in zip(['R','J1','J2','J3','best_of_menu','sensor_P'],
                               [*below,below.any(0)|~base_high,sensor]):
            vals=[elig.sum(),(elig&base_high).sum(),(elig&base_high&safe).sum(),(elig&~base_high&~safe).sum()]
            np.testing.assert_array_equal(capacity.loc[name,action,date],vals)
        if d in (0,21,44):
            m=d%5
            for t in (0,1,32,73,94):
                xp=cur[m,t-1]
                past_r=(xp[0]<=4 and xp[2:].max()>2)
                last_air=(r if past_r else h)[d,t-1] if t else zone[d,0]
                for j in (1,2,3,4):
                    air=air_at(zone[d,t],j,h[d,t],r[d,t])
                    np.testing.assert_allclose(prediction(cur[m,t],t,d,m,air,last_air),shadow[j-1,d,m,t],rtol=0,atol=1e-10)
    for (a,b,k),row in effects.loc[name].iterrows():
        diff=(daily.loc[(name,a),k]-daily.loc[(name,b),k]).loc[days].to_numpy()
        np.testing.assert_allclose(row,[diff.mean(),*np.percentile(diff[draws].mean(1),[2.5,97.5])],rtol=0,atol=1e-10)
print('Verified 450 daily, 540 capacity, 30 contrast rows, all commands, 380 recursive and 120 single-step tree transitions.')
