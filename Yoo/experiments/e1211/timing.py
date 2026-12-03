"""Replay the nearest equal-volume variants of residual and imitation schedules."""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1207"))
from replay import allowed_days, old, simulate

SOURCE = old.root / "e1210"
OUT = Path(os.environ.get("E1211_OUT", old.root / "e1211"))
TABLES = Path(os.environ.get("E1211_TABLES", HERE))
WORLDS = ("v11", "past148")
NAMES = ("full", "frozen", "prior", "record_matched", "record")
INDICES = [2, 5, 0, 6]


def project(air, target):
    lo = -np.max(air, axis=-1, keepdims=True)
    hi = 9000 - np.min(air, axis=-1, keepdims=True)
    for _ in range(52):
        mid = (lo + hi) / 2
        under = (air + mid).clip(0, 9000).mean(-1, keepdims=True) < target
        lo, hi = np.where(under, mid, lo), np.where(under, hi, mid)
    return (air + (lo + hi) / 2).clip(0, 9000)


def run_world(world):
    days = allowed_days()
    _, data = old.load_development(None)
    episodes = [(d, m) for d in days for m in range(5)]
    env = old.HistoryEnv({d:data[d] for d in days}, old.fast.FastDynamics(old.WORLDS[world] / "surrogate.pkl"))
    for seed in range(8):
        with np.load(SOURCE / f"{world}_{seed}.npz") as z:
            np.testing.assert_array_equal(z["days"], days)
            np.testing.assert_array_equal(z["arms"][INDICES], ["full_native","frozen_native","full_zero","record"])
            source = z["values"][INDICES, :, :, :3]
        air = source[..., 0]
        target = .99 * air[-1].mean(-1, keepdims=True)
        projected = project(air, target)
        np.testing.assert_allclose(projected.sum(-1)/4, np.broadcast_to(target[:,0]*95/4, projected.shape[:2]), rtol=0, atol=1e-7)
        plans = np.concatenate([projected, air[-1:]])
        paths = simulate(env, episodes, plans)
        np.testing.assert_allclose(paths[-1], source[-1], atol=1e-8, rtol=0)
        tmp = OUT / f"{world}_{seed}.partial.npz"
        np.savez_compressed(tmp, values=paths, arms=NAMES, days=days)
        tmp.replace(OUT / f"{world}_{seed}.npz")
        print(world, seed, flush=True)


if __name__ == "__main__":
    np.testing.assert_allclose(project(np.array([[0.,4000.,9000.]]), np.array([[5500.]])), [[1750,5750,9000]], atol=1e-8)
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run_world, WORLDS))
