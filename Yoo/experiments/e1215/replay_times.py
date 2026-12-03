"""Replay recorded command schedules with two fixed, trajectory-derived time partitions."""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1207'))
from replay import old, allowed_days, simulate

OUT = Path(os.environ.get('E1215_OUT',old.root/'e1215'))
TABLES = Path(os.environ.get('E1215_TABLES',HERE))
WORLDS = ('v11','past148')
SOURCES = ('altered','native')
SCHEDULES = ('native','altered','altered_high','altered_other','native_high','native_other')


def run_world(world):
    days = allowed_days()
    _,records = old.load_development(None)
    episodes = [(d,m) for d in days for m in range(5)]
    env = old.HistoryEnv({d:records[d] for d in days},old.fast.FastDynamics(old.WORLDS[world]/'surrogate.pkl'))
    initial = np.array([records[d]['state'][0,0] for d,m in episodes])
    for s in range(8):
        name = f'{world}_{s}.npz'
        with np.load(old.root/'e1210'/name) as orig, np.load(old.root/'e1214'/name) as alt:
            np.testing.assert_equal(orig['days'],days)
            np.testing.assert_equal(alt['days'],days)
            assert orig['arms'][2]=='full_native' and alt['arms'][0]=='full'
            native = orig['values'][2,...,:3]
            altered = alt['values'][0,...,:3]
        a,b = native[...,0],altered[...,0]
        plans,masks = [a,b],[]
        for path in (altered,native):
            before = np.column_stack([initial,path[:,:-1,1]])
            high = before > initial[:,None]+1
            masks.append(high)
            plans.extend([np.where(high,b,a),np.where(high,a,b)])
        paths = simulate(env,episodes,np.stack(plans))
        np.testing.assert_allclose(paths[:2],np.stack([native,altered]),atol=1e-8,rtol=0)
        dest = OUT/name
        tmp = dest.with_suffix('.partial.npz')
        np.savez_compressed(tmp,values=paths,high=masks,days=days,schedules=SCHEDULES)
        tmp.replace(dest)
        print(world,s,flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run_world,WORLDS))
