"""Execute the mean of four deterministic actions at each visited state."""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e1207'))
from replay import old, allowed_days, native

OUT = Path(os.environ.get('E1218_OUT', old.root / 'e1218'))
TABLES = Path(os.environ.get('E1218_TABLES', HERE))
GROUPS = {'even': (0, 2, 4, 6), 'odd': (1, 3, 5, 7)}
ARMS = ('full', 'frozen')


@torch.no_grad()
def run(world):
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    days = allowed_days()
    _, records = old.load_development(None)
    episodes = [(d, m) for d in days for m in range(5)]
    env = old.HistoryEnv({d: records[d] for d in days}, old.fast.FastDynamics(old.WORLDS[world]/'surrogate.pkl'))
    for group, seeds in GROUPS.items():
        for arm in ARMS:
            agents = [old.load(arm, seed) for seed in seeds]
            first = np.stack([native(arm, seed, world, episodes)[:, 0, 0] for seed in seeds])
            obs = env.reset(episodes)
            values = np.empty((len(episodes), env.T, 3))
            proposals = np.empty((4, len(episodes), env.T))
            for t in range(env.T):
                actions = np.stack([a.act_det(obs)[:, 0] for a in agents]).astype(float)
                assert np.isfinite(actions).all() and np.max(abs(actions)) <= 1
                proposals[:, :, t] = 4500 * (1 + actions)
                if t == 0:
                    np.testing.assert_allclose(proposals[:, :, t], first, rtol=0, atol=.05)
                obs, _, _, done, info = env.step(actions.mean(axis=0))
                values[:, t] = np.column_stack([info['air'], env.state[:, 0], env.state[:, 2:].max(axis=1)])
            assert done and np.isfinite(values).all()
            np.testing.assert_allclose(values[:, :, 0], proposals.mean(0), rtol=0, atol=1e-8)
            dest = OUT/f'{world}_{group}_{arm}.npz'
            temp = dest.with_suffix('.partial.npz')
            np.savez_compressed(temp, values=values, proposals=proposals, seeds=seeds,
                                day=[d for d,m in episodes], member=[m for d,m in episodes])
            temp.replace(dest)
            print(world, group, arm, flush=True)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run, old.WORLDS))
