"""Select one air scale using only early development trajectories."""
import argparse
import json
from pathlib import Path

import numpy as np


def metrics(z):
    return np.array([z['air'].astype(float).sum() / 800,
                     (z['nh4'] > 4).sum() * .075, (z['max_do'] > 2).sum() * .075])


def choose(root):
    eligible = []
    for scale in (800, 900, 1000, 1100, 1250):
        air, feasible = [], True
        for world in ('raw', 'refit'):
            for seed in range(10, 15):
                folder = Path(world) / f'p108_s{seed}'
                with np.load(root/'e201'/folder/f'shield_actor_{scale}.npz') as z, np.load(root/'e199'/folder/'actor_1000.npz') as ref:
                    for key in ('member', 'day'):
                        np.testing.assert_array_equal(z[key], ref[key])
                    candidate, baseline = metrics(z), metrics(ref)
                feasible &= bool(np.all(candidate[1:] <= baseline[1:] + 1e-8))
                air.append(candidate[0])
        if feasible:
            eligible.append((np.mean(air), abs(scale-1000), scale))
    return dict(scale=min(eligible)[2] if eligible else None, eligible=eligible)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with args.output.open('x') as f:
        json.dump(choose(args.root), f, indent=2)
