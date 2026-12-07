"""Recount saved paths, audit off-diagonal predictions, and verify paired contrasts."""
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.getenv('E1305_OUT',root/'e1305'))
names=('legacy','mapped')
with np.load(root/'e1287/inputs.npz') as z:
    days,blocks,state,exo,zone=[z[k] for k in ('days','blocks','state','exo','zone')]
daily=pd.read_csv(out/'daily.csv').set_index(['evaluation','source','rule','day']).sort_index()
ef=pd.read_csv(out/'effects.csv').set_index(['evaluation','source','rule','base','metric'])
fac=pd.read_csv(out/'factors.csv').set_index(['rule','factor','fixed','metric'])
assert (len(daily),len(ef),len(fac),len(set(days)))==(360,32,20,45)
rng=np.random.default_rng(0)
draw=np.column_stack([rng.choice(np.flatnonzero(blocks==b),(3000,int(sum(blocks==b)))) for b in sorted(set(blocks))])


def scores(q):
    return np.array([np.count_nonzero(q[...,0]>4),np.count_nonzero((q[...,2:]>2).any(-1))])*3


def check(table,key,values):
    for j,metric in enumerate(('nh4','max_do')):
        per_day=values[:,j]
        ci=np.quantile(per_day[draw].mean(axis=1),[.025,.975])
        np.testing.assert_allclose(table.loc[(*key,metric)],[per_day.mean(),*ci],atol=1e-10)


y={}
for e,env in enumerate(names):
    file=['e30/prepared/surrogate.pkl','e35/zone_fix/corrected_surrogate.pkl'][e]
    with (root/file).open('rb') as f: model=pickle.load(f)
    with np.load(out/f'{env}.npz') as z:
        np.testing.assert_array_equal(z['days'],days)
        np.testing.assert_array_equal(z['blocks'],blocks)
        assert list(z['sources'])==list(names) and list(z['rules'])==['B','D']
        paths=z['states']
    with np.load(root/f'e1287/{env}.npz') as z: factual=z['factual']
    with np.load(root/f'e1302/{env}.npz') as z: ref=z['states'][:2]
    for i,source in enumerate(names):
        with np.load(root/f'e1304/{source}.npz') as z:
            air=z['flows'][[0,2]]
            directions=z['directions'][[0,2]]
            if source==env: np.testing.assert_array_equal(paths[i],z['states'][[0,2]])
        with np.load(root/f'e1302/{source}.npz') as z: options=z['flows'][[3,1,2]]
        for a,rule in enumerate(('B','D')):
            vals=[]; base=[]
            for d,key in enumerate(days):
                q=paths[i,a,d]
                target=options[directions[a,d]+1,d,np.arange(95)[None,:]]
                np.testing.assert_array_equal(air[a,d],target)
                vol=zone[d,:95].sum()*.25
                det=scores(q)
                comps=np.stack([scores(r[d]) for r in ref])
                np.testing.assert_allclose(daily.loc[(env,source,rule,key)],[.982*vol,*det,vol,*comps.ravel()],rtol=0,atol=1e-8)
                vals.append(det)
                base.append(comps)
            for b,tag in enumerate(('L','U')):
                values=np.array(vals)-np.array(base)[:,b]
                check(ef,(env,source,rule,tag),values)
                if tag=='U': y[rule,e,i]=values
            if source!=env:
                # Rebuild one complete off-diagonal path per rule and evaluator.
                d,m=(7+e*17+a*5,1+2*a)
                cur,prev=state[d,0],zone[d,0]
                for t,flow in enumerate(air[a,d,m]):
                    x=np.r_[cur,exo[d,t],flow/1000,prev/1000][None]
                    pred=np.clip(cur+[est.predict(x)[0] for est in model['models'][m]],0,model['hi'])
                    cur=np.maximum(0,state[d,t+1]+(pred-factual[d,m,t]))
                    np.testing.assert_allclose(paths[i,a,d,m,t],cur,rtol=0,atol=1e-10)
                    prev=flow
for a in ('B','D'):
    for i,k in enumerate(names):
        check(fac,(a,'evaluation',k),y[a,1,i]-y[a,0,i])
        check(fac,(a,'source',k),y[a,i,1]-y[a,i,0])
    check(fac,(a,'interaction','both'),(y[a,1,1]-y[a,1,0])-(y[a,0,1]-y[a,0,0]))
with np.load(root/'e1304/legacy.npz') as l,np.load(root/'e1304/mapped.npz') as m:
    print('Direction mismatches B,D, of 21375:',(l['directions'][[0,2]]!=m['directions'][[0,2]]).sum((1,2,3)))
print('Matched originals, source commands, four independent cross paths, 360 date rows, 52 intervals verified.')
