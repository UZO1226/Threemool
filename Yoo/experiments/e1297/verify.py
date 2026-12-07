"""Reconstruct source assignments with scalar sorts and count threshold exceedances."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.getenv('E1297_OUT',root/'e1297'))
with np.load(root/'e1287/inputs.npz') as z:
    days, blocks = z['days'], z['blocks']
    flow, state = z['zone'][:,:95].sum(-1), z['state'][:,1:]
obs = np.stack([state[...,0],state[...,2:].max(-1)],axis=-1)
real = np.count_nonzero(obs > [4,2],axis=1)*15
summary = pd.read_csv(out/'effects.csv').set_index(['model','tie','arm','comparator','metric']).sort_index()
by_day = pd.read_csv(out/'daily.csv').set_index(['model','tie','arm','day']).sort_index()
assert len(days)==45 and len(summary)==32 and len(by_day)==540
with np.load(out/'legacy.npz') as z:
    slots=z['slots']
for a,arm in enumerate(('none','shield','risk')):
    for seed in range(5):
        with np.load(root/f'e155/main/log_train_v11_fcsrl_s{seed}_{arm}_1000.npz') as z:
            key={k:i for i,k in enumerate(zip(z['day'],z['member']))}
            raw=z['air']
        for d,date in enumerate(days):
            for m in range(5):
                rates=raw[key[date,m]]
                for t in range(0,95,4):
                    group=range(t,min(95,t+4))
                    source=sorted(group,key=lambda k:(flow[d,k],k))
                    for i in range(2):
                        target=sorted(group,key=lambda k:(rates[k],flow[d,k] if i==0 else k,k))
                        assert list(slots[i,a,seed,d,m,target])==source
print('Local source slots from all 15 logs agree with both tie choices.')
for model in ('legacy','mapped'):
    with np.load(out/f'{model}.npz') as z:
        np.testing.assert_array_equal(z['slots'],slots)
        np.testing.assert_array_equal(z['days'],days)
        q=z['quality']
    rng=np.random.default_rng(0)
    draws=np.column_stack([rng.choice(ids,(3000,len(ids))) for b in sorted(set(blocks))
                           for ids in [np.where(blocks==b)[0]]])
    for i,tie in enumerate(('record','clock')):
        for a,arm in enumerate(('none','shield','risk')):
            daily=np.stack([np.count_nonzero(q[i,a,...,j]>cut,axis=(0,2,3))*15/25
                            for j,cut in enumerate((4,2))],axis=1)
            rows=by_day.loc[model,tie,arm].loc[days]
            np.testing.assert_allclose(rows[['nh4','max_do']],daily)
            np.testing.assert_allclose(rows[['observed_nh4','observed_max_do']],real)
            for d in range(len(days)):
                placed=flow[d,slots[i,a,:,d]]
                off=np.mean(abs(placed/flow[d]-1)>.1)
                np.testing.assert_allclose(rows.iloc[d].off10,off)
            if a==0:
                none=daily
                continue
            for comparator,base in [('none',none),('recorded',real)]:
                delta=daily-base
                ci=np.percentile(delta[draws].mean(1),[2.5,97.5],axis=0)
                for j,metric in enumerate(('nh4','max_do')):
                    row=summary.loc[model,tie,arm,comparator,metric]
                    np.testing.assert_allclose(row[['difference','lo','hi']],
                                               [delta[:,j].mean(),*ci[:,j]],atol=1e-10)
print('540 daily rows, 32 contrasts, all source permutations and magnitude departures verified.')
