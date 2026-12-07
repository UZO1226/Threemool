"""Check ranks, daily endpoints, and grouped intervals from the archived output."""
from pathlib import Path
import os
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.environ.get('E1296_OUT',root/'e1296'))
daily = pd.read_csv(out/'daily.csv').set_index(['model','arm','day'])
effects = pd.read_csv(out/'effects.csv').set_index(['model','arm','metric'])
with np.load(root/'e1287/inputs.npz') as z:
    days, blocks, zone = z['days'], z['blocks'], z['zone'][:,:95]
assert len(set(days)) == 45 and len(daily) == 270 and len(effects) == 8
for model in ('legacy','mapped'):
    with np.load(out/f'{model}.npz') as z:
        np.testing.assert_array_equal(z['days'],days)
        slots, quality = z['slots'], z['quality']
    assert quality.shape == (3,5,45,5,95,2)
    rng = np.random.default_rng(0)
    sample = np.concatenate([rng.choice(np.where(blocks==b)[0],(3000,int((blocks==b).sum())))
                             for b in sorted(set(blocks))],axis=1)
    for a,arm in enumerate(('none','shield','risk')):
        for seed in range(5):
            src = root/'e155/main'/f'log_train_v11_fcsrl_s{seed}_{arm}_1000.npz'
            with np.load(src) as log:
                ids = dict(zip(zip(log['day'],log['member']),range(len(log['day']))))
                rates = log['air']
            for i,d in enumerate(days):
                volume = zone[i].sum(1)
                order = sorted(range(95),key=volume.__getitem__)
                for m in range(5):
                    series = rates[ids[d,m]]
                    by_rate = sorted(range(95),key=series.__getitem__)
                    np.testing.assert_array_equal(slots[a,seed,i,m,by_rate],order)
        for i,d in enumerate(days):
            value = [15*np.count_nonzero(quality[a,:,i,:,:,j] > limit)/25
                     for j,limit in enumerate((4,2))]
            np.testing.assert_allclose(value,daily.loc[model,arm,d].to_numpy())
        if a:
            for metric in ('nh4','max_do'):
                changes = (daily.loc[model,arm][metric]-daily.loc[model,'none'][metric]).loc[days].to_numpy()
                np.testing.assert_allclose(effects.loc[model,arm,metric][['delta','lo','hi']].to_numpy(),
                    [changes.mean(),*np.percentile(changes[sample].mean(axis=1),[2.5,97.5])],atol=1e-10)
print('All source permutations, 270 daily rows and eight intervals reproduced.')
