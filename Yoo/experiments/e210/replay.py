"""Extend the frozen e199 actor sweep while replaying its original anchor."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'e199'))
import run as e199


def replay(root, prefix, seed, model):
    torch.set_num_threads(1)
    c = e199.choices
    c.base.DeviceConfig().select_device(-1)
    env, _, episodes, policy, _, _ = c.load(prefix, seed)
    if model == 'refit':
        env.dyn = c.trial.fast.FastDynamics(root/f'e198/prefix{prefix}/surrogate.pkl')
    cell = Path(model)/f'p{prefix}_s{seed}'
    dest = root/'e210'/cell
    dest.mkdir(parents=True, exist_ok=True)
    for value in (1000, 1500, 1750):
        path = dest/f'actor_{value}.npz'
        if value != 1000 and path.exists():
            continue
        values = e199.simulate(env, episodes, policy, 'actor', value)
        values.update(day=np.array([d for d,_ in episodes]), member=env.member)
        if value == 1000:
            with np.load(root/'e199'/cell/path.name) as original:
                for key, v in values.items():
                    np.testing.assert_array_equal(v, original[key])
        else:
            temp = path.with_suffix('.part.npz')
            np.savez_compressed(temp, **values)
            temp.replace(path)
    print(prefix, seed, model, 'anchor identical, both new settings saved', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('prefix', type=int)
    p.add_argument('seed', type=int)
    p.add_argument('model', choices=['raw','refit'])
    a = p.parse_args()
    replay(a.root, a.prefix, a.seed, a.model)
