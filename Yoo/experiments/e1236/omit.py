"""Run each fixed three-policy subset on its own visited states."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e1218'))
from ensemble import GROUPS, old, allowed_days, native

OUT = Path(os.environ.get('E1236_OUT', old.root / 'e1236'))


@torch.no_grad()
def run(world):
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    dates = allowed_days()
    episodes = list(product(dates, range(5)))
    _, records = old.load_development(None)
    env = old.HistoryEnv({d: records[d] for d in dates}, old.fast.FastDynamics(old.WORLDS[world] / 'surrogate.pkl'))
    for group, seeds in GROUPS.items():
        agents = {s: old.load('full', s) for s in seeds}
        starts = {s: native('full', s, world, episodes)[:, 0, 0] for s in seeds}
        for omitted in seeds:
            kept = [s for s in seeds if s != omitted]
            obs = env.reset(episodes)
            values = np.empty((len(obs), env.T, 3))
            proposals = np.empty((3, len(obs), env.T))
            for t in range(env.T):
                actions = np.stack([agents[s].act_det(obs)[:, 0] for s in kept]).astype(float)
                assert np.isfinite(actions).all() and np.abs(actions).max() <= 1
                proposals[:, :, t] = 4500 * (1 + actions)
                if t == 0:
                    np.testing.assert_allclose(proposals[:, :, t], [starts[s] for s in kept], atol=.05, rtol=0)
                obs, _, _, done, info = env.step(actions.mean(0))
                values[:, t] = np.column_stack((info['air'], env.state[:, 0], env.state[:, 2:].max(1)))
            assert done and np.isfinite(values).all()
            np.testing.assert_allclose(proposals.mean(0), values[:, :, 0], rtol=0, atol=1e-8)
            dest = OUT / f'{world}_omit{omitted}.npz'
            temp = dest.with_suffix('.partial.npz')
            np.savez_compressed(temp, values=values, proposals=proposals, seeds=kept, omitted=omitted,
                                day=[d for d, m in episodes], member=[m for d, m in episodes])
            temp.replace(dest)
            print(world, group, omitted, flush=True)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run, old.WORLDS))
