"""Replay pointwise mean solo schedules and compare them at equal daily volume."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import os
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e1207'))
from replay import allowed_days, native, old, schedules, simulate

OUT = Path(os.environ.get('E1237_OUT', old.root / 'e1237'))
ARMS = ['mean_schedule', 'ensemble', 'mean_matched', 'ensemble_matched']
GROUPS = {'even': (0,2,4,6), 'odd': (1,3,5,7)}
COMPARISONS = [('mean_schedule','solo'), ('ensemble','mean_schedule'),
               ('ensemble_matched','mean_matched')]


def daily(paths):
    air, nh, do = np.moveaxis(paths, -1, 0)
    scores = np.column_stack((air.sum(1)*.25, (nh>4).sum(1)*15, (do>2).sum(1)*15))
    return scores.reshape(-1,5,3).mean(1)


def run(world):
    days = allowed_days()
    episodes = list(product(days, range(5)))
    _, records = old.load_development(None)
    env = old.HistoryEnv({d:records[d] for d in days}, old.fast.FastDynamics(old.WORLDS[world]/'surrogate.pkl'))
    rows = []
    for group, seeds in GROUPS.items():
        solo = np.stack([native('full', s, world, episodes) for s in seeds])
        with np.load(old.root / f'e1218/{world}_{group}_full.npz') as z:
            assert list(zip(z['day'],z['member'])) == episodes
            np.testing.assert_equal(z['seeds'], seeds)
            parent = z['values']
        original = np.stack([solo[:,:,:,0].mean(0), parent[:,:,0]])
        plans = schedules(original)[:4]
        np.testing.assert_allclose(plans[0].sum(1)*.25, solo[:,:,:,0].sum(2).mean(0)*.25, atol=1e-6, rtol=0)
        values = simulate(env, episodes, plans)
        np.testing.assert_allclose(values[1], parent, atol=1e-8, rtol=0)
        dest = OUT/f'{world}_{group}.npz'
        temp = dest.with_suffix('.partial.npz')
        np.savez_compressed(temp, arms=ARMS, values=values, seeds=seeds, day=[d for d,m in episodes],
                            member=[m for d,m in episodes])
        temp.replace(dest)
        levels = {name: daily(path) for name,path in zip(ARMS,values)}
        levels['solo'] = np.mean([daily(x) for x in solo],axis=0)
        for arm, ref in COMPARISONS:
            for period, section in [('all',slice(None)),('early',slice(16)),('late',slice(16,None))]:
                a,b = levels[arm][section],levels[ref][section]
                delta = (a-b).mean(0)
                by_date = ((a[:,1:] - b[:,1:]) < 0).all(1)
                rows.append([world,group,arm,ref,period,*a.mean(0),*b.mean(0),*delta,
                             by_date.sum(), (delta[1:]<0).all()])
    return rows


if __name__ == '__main__':
    # The unscaled ensemble schedule is second. Last two schedules share a budget.
    toy = schedules(np.array([[[2.,6.]], [[8.,8.]]]))[:4,0]
    np.testing.assert_allclose(toy, [[2,6],[8,8],[2,6],[4,4]])
    OUT.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(2) as pool:
        rows = sum(pool.map(run,old.WORLDS), [])
    cols = 'world group arm ref period air nh do ref_air ref_nh ref_do delta_air delta_nh delta_do dates_both both'.split()
    frame = pd.DataFrame(rows, columns=cols)
    frame.to_csv(HERE/'scores.csv',index=False)
    print(frame.query("period=='all'").round(3).to_string(index=False))
