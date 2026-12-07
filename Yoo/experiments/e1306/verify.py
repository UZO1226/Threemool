"""Check each command using its preceding state and the original zone measurements."""
import os
from pathlib import Path
import pickle
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.getenv('E1306_OUT',root/'e1306'))
daily=pd.read_csv(out/'daily.csv').set_index(['model','arm','day']).sort_index()
effects=pd.read_csv(out/'effects.csv').set_index(['model','arm','base','metric'])
assert len(daily)==540 and len(effects)==28
with np.load(root/'e1287/inputs.npz') as z:
    days,blocks,state,exo,zone=[z[k] for k in ('days','blocks','state','exo','zone')]
rng=np.random.default_rng(0)
draws=np.column_stack([rng.choice(ii,(3000,len(ii))) for ii in (np.flatnonzero(blocks==k) for k in np.unique(blocks))])
for model,file in [('legacy','e30/prepared/surrogate.pkl'),('mapped','e35/zone_fix/corrected_surrogate.pkl')]:
    with (root/file).open('rb') as f: dynamics=pickle.load(f)
    with np.load(root/f'e1287/{model}.npz') as z: factual=z['factual']
    with np.load(root/f'e1302/{model}.npz') as z: base=z['states'][:2]
    with np.load(out/f'{model}.npz') as z:
        np.testing.assert_array_equal(z['days'],days)
        np.testing.assert_array_equal(z['blocks'],blocks)
        assert list(z['rules'])==list('XAHD')
        paths,applied,direction=[z[k] for k in ('states','flows','directions')]
    for a,label in enumerate('LUXAHD'):
        for d,date in enumerate(days):
            q=base[a,d] if a<2 else paths[a-2,d]
            before=np.concatenate([np.broadcast_to(state[d,0],(5,1,5)),q[:,:-1]],axis=1)
            exceptional=(before[...,0]<=4)&(before[...,2:]>2).any(-1)
            if label in 'XAH':
                code=np.ones((5,95),int)
            else:
                code=np.zeros((5,95),int)
            if label in 'XD': code[exceptional]=-1
            if label=='A': code[exceptional]=0
            raw=zone[d,:95]
            volume=.25*raw.sum()*(1 if label=='L' else .982)
            vals=[volume,3*(q[...,0]>4).sum(),3*(q[...,2:]>2).any(-1).sum(),
                  (code==1).mean()*100,(code==-1).mean()*100]
            np.testing.assert_allclose(daily.loc[(model,label,date)],vals,rtol=0,atol=1e-8)
            if a<2: continue
            np.testing.assert_array_equal(direction[a-2,d],code)
            front=raw[:,:2].sum(-1); aerobic=raw[:,2:].sum(-1)
            shift=.018*np.minimum(front,aerobic)*code
            air=applied[a-2,d]
            for group,total,sign in [(slice(0,2),front,-1),(slice(2,5),aerobic,1)]:
                multiplier=.982+sign*shift/np.where(total>0,total,1)
                np.testing.assert_allclose(air[...,group],raw[:,group]*multiplier[...,None],rtol=0,atol=1e-10)
            if label in 'XA' and d==8*a:
                m=a
                cur,prev=state[d,0],raw[0]
                for t,flow in enumerate(air[m]):
                    feat=np.r_[cur,exo[d,t],flow/1000,prev/1000][None]
                    est=np.clip(cur+[tree.predict(feat)[0] for tree in dynamics['models'][m]],0,dynamics['hi'])
                    cur=np.maximum(0,state[d,t+1]+(est-factual[d,m,t]))
                    np.testing.assert_allclose(cur,q[m,t],atol=1e-10,rtol=0)
                    prev=flow
    for (arm,base_name,metric),row in effects.loc[model].iterrows():
        dv=(daily.loc[(model,arm),metric]-daily.loc[(model,base_name),metric]).loc[days].to_numpy()
        np.testing.assert_allclose(row,[dv.mean(),*np.quantile(dv[draws].mean(1),[.025,.975])],rtol=0,atol=1e-10)
print('All commands and directions, four independent candidate paths, 540 date rows and 28 intervals verified.')
