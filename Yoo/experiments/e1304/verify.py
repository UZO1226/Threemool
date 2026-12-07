"""Rebuild action decisions, volumes and paired effects from the stored paths."""
from pathlib import Path
import os
import pickle
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.getenv('E1304_OUT', root/'e1304'))
daily = pd.read_csv(out/'daily.csv').set_index(['model','arm','day'])
effects = pd.read_csv(out/'effects.csv').set_index(['model','arm','comparator','metric'])
assert (len(daily), len(effects)) == (450, 24)
with np.load(root/'e1287/inputs.npz') as z:
    days, blocks, state, zone, exo = [z[k] for k in ('days','blocks','state','zone','exo')]
assert len(set(days)) == 45
for model, file in [('legacy','e30/prepared/surrogate.pkl'),('mapped','e35/zone_fix/corrected_surrogate.pkl')]:
    with (root/file).open('rb') as f:
        fit = pickle.load(f)
    with np.load(root/f'e1287/{model}.npz') as z:
        factual = z['factual']
    with np.load(root/f'e1302/{model}.npz') as z:
        ref = z['states'][:2]
    with np.load(out/f'{model}.npz') as z:
        assert list(z['arms']) == ['B','N','D']
        np.testing.assert_array_equal(z['days'],days)
        np.testing.assert_array_equal(z['blocks'],blocks)
        paths, actual_air, directions = z['states'],z['flows'],z['directions']
    for a, label in enumerate(['L','U','B','N','D']):
        for d, date in enumerate(days):
            raw = zone[d,:95]
            q = ref[a,d] if a<2 else paths[a-2,d]
            before = np.concatenate((np.repeat(state[d:d+1,:1],5,axis=0),q[:,:-1]),axis=1)
            nh, ox = before[...,0]>4, (before[...,2:]>2).any(-1)
            code = np.zeros(nh.shape, int)
            if label in ('B','N'):
                code[nh & ~ox] = 1
            if label in ('B','D'):
                code[~nh & ox] = -1
            vol = .25 * raw.sum() * (1 if label=='L' else .982)
            expected = [vol,(q[...,0]>4).sum()*3,(q[...,2:]>2).any(-1).sum()*3,
                        100*(code==1).mean(),100*(code==-1).mean(),100*(ox & nh).mean()]
            np.testing.assert_allclose(daily.loc[(model,label,date)],expected,atol=1e-9,rtol=1e-13)
            if a<2:
                continue
            np.testing.assert_array_equal(directions[a-2,d],code)
            front, aerobic = raw[:,:2].sum(1), raw[:,2:].sum(1)
            shifted = .018*np.minimum(front,aerobic)*code
            air = actual_air[a-2,d]
            for total, sl, sign in [(front,slice(None,2),-1),(aerobic,slice(2,None),1)]:
                ratio = .982 + sign*shifted/np.where(total>0,total,1)
                np.testing.assert_allclose(air[...,sl],raw[:,sl]*ratio[...,None],atol=1e-10,rtol=0)
            if d == a*7:
                m = a
                current, prev = state[d,0], raw[0]
                for t in range(95):
                    flow = air[m,t]
                    features = np.r_[current,exo[d,t],flow/1000,prev/1000][None]
                    estimate = np.clip(current+[tree.predict(features)[0] for tree in fit['models'][m]],0,fit['hi'])
                    current = np.maximum(0,state[d,t+1]+(estimate-factual[d,m,t]))
                    np.testing.assert_allclose(q[m,t],current,atol=1e-10,rtol=0)
                    prev = flow
    rng = np.random.default_rng(0)
    draws = np.column_stack([rng.choice(np.flatnonzero(blocks==b),(3000,sum(blocks==b))) for b in sorted(set(blocks))])
    for (arm,comp,metric),row in effects.loc[model].iterrows():
        diff = (daily.loc[(model,arm),metric]-daily.loc[(model,comp),metric]).loc[days].to_numpy()
        np.testing.assert_allclose(row,[diff.mean(),*np.quantile(diff[draws].mean(1),[.025,.975])],atol=1e-10)
print('All directions, commands, 6 scalar trajectories, 450 date summaries and 24 intervals verified.')
