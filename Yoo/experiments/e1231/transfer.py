"""Compare directional resource and quality advantages across dates and simulators."""
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/jio/fcsrl_src/results')
METRICS = ['air', 'nh4', 'do']
WORLDS = ['v11', 'past148']
METHODS = ['record', 'prior', 'full_members', 'frozen_members', 'full_ensemble', 'frozen_ensemble']


def daily(paths):
    assert paths.shape[:2] == (165, 95) and np.isfinite(paths).all()
    episodes = np.stack([paths[:,:,0].sum(1)/4, (paths[:,:,1]>4).sum(1)*15,
                         (paths[:,:,2]>2).sum(1)*15], axis=-1)
    return episodes.reshape(33, 5, 3).mean(1)


def collect():
    manifest = json.loads((HERE.parent/'e30/data_manifest.json').read_text())['splits']
    days = [manifest['train'][i] for i in range(148,188) if not 161 <= i < 168]
    assert sorted(set(days)) == days and not set(days).intersection(manifest['val']+manifest['test'])
    rows = []
    for world in WORLDS:
        for offset, group in enumerate(['even', 'odd']):
            seeds = list(range(offset, 8, 2))
            draws = []
            for seed in seeds:
                with np.load(ROOT/'e1210'/f'{world}_{seed}.npz') as z:
                    np.testing.assert_array_equal(z['days'], days)
                    arms, paths = z['arms'].tolist(), z['values']
                    scores = [daily(paths[arms.index(name)]) for name in
                              ['record','full_zero','full_native','frozen_native']]
                    np.testing.assert_allclose(scores[1], daily(paths[arms.index('frozen_zero')]), atol=.001, rtol=0)
                    draws.append(scores)
            means = list(np.mean(draws, axis=0))
            for arm in ['full','frozen']:
                with np.load(ROOT/'e1218'/f'{world}_{group}_{arm}.npz') as z:
                    np.testing.assert_array_equal(z['day'], np.repeat(days,5))
                    np.testing.assert_array_equal(z['member'], np.tile(range(5),33))
                    np.testing.assert_array_equal(z['seeds'], seeds)
                    means.append(daily(z['values']))
            for method, values in zip(METHODS,means,strict=True):
                for i, (day, row) in enumerate(zip(days,values,strict=True)):
                    rows.append([world,group,method,day,'early' if i<16 else 'late',*row])
    return pd.DataFrame(rows, columns=['world','group','method','day','period',*METRICS])


def main():
    days = collect()
    levels = days.groupby(['world','period','group','method'])[METRICS].mean()
    pairs = []
    for (world,period,group), level in levels.groupby(level=[0,1,2]):
        scores = level.droplevel([0,1,2])
        for a,b in permutations(METHODS,2):
            x,y = scores.loc[a].to_numpy(), scores.loc[b].to_numpy()
            ok = (x[0]<=.99*y[0]) and (x[1:]<=y[1:]).all()
            pairs.append([world,period,group,a,b,100*(x[0]/y[0]-1),*(x[1:]-y[1:]),ok])
    contrasts = pd.DataFrame(pairs,columns='world period group method reference air_pct nh4_delta do_delta passes'.split())
    both = contrasts.groupby(['method','reference','world','period']).passes.all().unstack(['world','period'])
    transfer = []
    for src in WORLDS:
        valid = both[src,'early']
        for dst in WORLDS:
            survives = valid & both[dst,'late']
            transfer.append([src,dst,int(valid.sum()),int(survives.sum())])
    days.to_csv(HERE/'daily.csv', index=False)
    levels.to_csv(HERE/'levels.csv')
    contrasts.to_csv(HERE/'pairs.csv',index=False)
    both.columns = ['_'.join(key) for key in both.columns]
    both['all_four'] = both.all(axis=1)
    both.to_csv(HERE/'joint.csv')
    routes = pd.DataFrame(transfer,columns='source target eligible retained'.split())
    routes.to_csv(HERE/'transfer.csv',index=False)
    print('Primary and comparators:')
    print(both.loc['full_ensemble'].to_string())
    print('Survive all four:',list(both[both.all_four].index))
    print(routes.to_string(index=False))


if __name__ == '__main__':
    main()
