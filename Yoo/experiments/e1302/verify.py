"""Check reconstructed commands, raw tree predictions, daily scores and intervals."""
import os
import pickle
from pathlib import Path
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.getenv('E1302_OUT',root/'e1302'))
daily=pd.read_csv(out/'daily.csv').set_index(['model','arm','day'])
effects=pd.read_csv(out/'effects.csv').set_index(['model','arm','comparator','metric'])
stage=pd.read_csv(out/'stage.csv').set_index(['day','arm'])
with np.load(root/'e1287/inputs.npz') as z:
    state,zone,exo,days,blocks=[z[k] for k in ('state','zone','exo','days','blocks')]
assert len(daily)==360 and len(effects)==20 and len(stage)==180
for model,path in [('legacy','e30/prepared/surrogate.pkl'),('mapped','e35/zone_fix/corrected_surrogate.pkl')]:
    with (root/path).open('rb') as f: dyn=pickle.load(f)
    with np.load(root/f'e1287/{model}.npz') as z: factual=z['factual']
    with np.load(out/f'{model}.npz') as z:
        q,flows=z['states'],z['flows']
        np.testing.assert_array_equal(z['days'],days)
        np.testing.assert_array_equal(z['blocks'],blocks)
    for a,arm in enumerate(('L','U','H','R')):
        for d,key in enumerate(days):
            raw=zone[d,:95]; expected=raw.copy()
            if arm!='L':
                first=raw[:,:2].sum(1); last=raw[:,2:].sum(1)
                for total,idx,sgn in [(first,slice(0,2),-1),(last,slice(2,5),1)]:
                    sign={'H':sgn,'R':-sgn,'U':0}[arm]
                    shift=.018*np.minimum(first,last)
                    ratio=.982+sign*shift/np.where(total>0,total,1.)
                    expected[:,idx]=raw[:,idx]*ratio[:,None]
            np.testing.assert_allclose(flows[a,d],expected,rtol=1e-14,atol=1e-12)
            nh4=(q[a,d,...,0]>4).sum()*15/5
            do=(q[a,d,...,2:]>2).any(axis=-1).sum()*15/5
            np.testing.assert_allclose(daily.loc[(model,arm,key)],[.25*expected.sum(),nh4,do])
            v=.25*expected.sum(0)
            shift=100*((v[2:]).sum()-.982*.25*raw[:,2:].sum())/(.25*raw.sum())
            np.testing.assert_allclose(stage.loc[(key,arm)],[*v,shift],atol=1e-10)
        if arm in ('H','R'):
            d,m=a*5,a
            s=state[d,0].copy(); previous=zone[d,0]
            for t,air in enumerate(flows[a,d]):
                x=np.r_[s,exo[d,t],air/1000,previous/1000][None,:]
                step=np.clip(s+[tree.predict(x)[0] for tree in dyn['models'][m]],0,dyn['hi'])
                s=np.maximum(0,state[d,t+1]+(step-factual[d,m,t]))
                np.testing.assert_allclose(q[a,d,m,t],s,rtol=0,atol=1e-10)
                previous=air
    rng=np.random.default_rng(0)
    draw=np.column_stack([rng.choice(np.where(blocks==k)[0],(3000,sum(blocks==k))) for k in sorted(set(blocks))])
    for (arm,comp,metric),row in effects.loc[model].iterrows():
        delta=(daily.loc[(model,arm),metric]-daily.loc[(model,comp),metric]).loc[days].to_numpy()
        np.testing.assert_allclose(row,[delta.mean(),*np.quantile(delta[draw].mean(axis=1),[.025,.975])],atol=1e-10)
print('Verified 4 schedules, 4 independent scalar paths, 360 daily rows, 180 stage rows and 20 intervals.')
