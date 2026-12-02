"""Compare stored candidate costs with six independent evening rollouts on each held fit date."""
import argparse
from pathlib import Path

import numpy as np


def physical(archive, end):
    air, nh, do = (archive[k][:,:end] for k in ("air","nh4","max_do"))
    return np.column_stack((-.25*air.sum(axis=1), 15*(nh>4).sum(axis=1),
                            15*(do>2).sum(axis=1), nh.mean(axis=1)))


def check(root, seed, world):
    parent = root / "e325_overnight" / f"s{seed}" / "fit" / world
    dest = root / "e326_joint_horizons" / f"s{seed}" / "training" / world
    horizons = (95, 120)
    with np.load(parent / "neutral.npz") as neutral:
        dates = neutral["day"][::5]
        np.testing.assert_array_equal(neutral["day"], np.repeat(dates, 5))
        members = np.tile(np.arange(5), len(dates))
        np.testing.assert_array_equal(neutral["member"], members)
        base = np.stack([physical(neutral,h) for h in horizons])
    stored = []
    for i, day in enumerate(dates):
        with np.load(dest / f"{day}.npz") as f:
            assert f["day"].item() == day
            np.testing.assert_array_equal(f["member"], np.arange(5))
            np.testing.assert_allclose(f["volume"], -base[:,5*i:5*i+5,0], rtol=0, atol=1e-9)
            stored.append(f["cost"])
    costs = np.concatenate(stored, axis=1)
    for step in (72, 78):
        for profile, name in enumerate(("flat", "front", "back"),1):
            with np.load(parent / f"t{step}_{name}.npz") as pulse:
                np.testing.assert_array_equal(pulse["day"], np.repeat(dates,5))
                np.testing.assert_array_equal(pulse["member"], members)
                expected = np.stack([physical(pulse,h) for h in horizons])-base
            np.testing.assert_allclose(costs[:,:,3*(step//6)+profile,:], expected, rtol=0, atol=1e-9)
    print(f"{seed} {world}: matched both horizons, six actions, {len(members)} trajectories")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--world", nargs="+", choices=("raw","refit"), default=("raw","refit"))
    args = p.parse_args()
    for seed in range(10,15):
        for world in args.world:
            check(args.root, seed, world)
