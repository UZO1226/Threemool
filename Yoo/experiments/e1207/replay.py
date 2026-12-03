"""Replay native and equal-volume daily air schedules with identical process inputs."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e178"))
import closed_map as old

ROOT = old.root
OUT = Path(os.getenv("E1207_OUT", ROOT/"e1207"))
TABLES = Path(os.getenv("E1207_TABLES", HERE))
NAMES = ("full_native", "frozen_native", "full_matched", "frozen_matched", "uniform")


def allowed_days():
    split = json.loads((HERE.parent/"e30/data_manifest.json").read_text())["splits"]
    banned = set(split["test"] + split["val"])
    for i in (21, 49, 77, 105, 133, 161):
        banned.update(split["train"][i:i+7])
    days = [d for d in split["train"][148:188] if d not in banned]
    assert len(days) == 33
    return days


def native(arm, seed, world, episodes):
    path = ROOT/f"e174/main/{arm}/seed_{seed}/{world}_off.npz"
    with np.load(path) as z:
        mask = np.isin(z["day"], [d for d, _ in episodes])
        assert list(zip(z["day"][mask], z["member"][mask])) == episodes
        return np.stack([z[k][mask] for k in ("air", "nh4", "do")], axis=-1)


def schedules(air):
    totals = air.sum(-1)
    assert np.all(totals > 0)
    budget = totals.min(0)
    scaled = air*(budget/totals)[..., None]
    flat = np.broadcast_to(budget[:, None]/air.shape[-1], air.shape[1:])
    plans = np.concatenate([air, scaled, flat[None]])
    assert plans.min() >= 0 and plans.max() <= 9000 + 1e-9
    np.testing.assert_allclose(plans[2:].sum(-1)*.25, np.tile(budget,(3,1))*.25, rtol=0, atol=1e-6)
    return plans


def simulate(env, episodes, plans):
    count, n, steps = plans.shape
    env.reset(episodes*count)
    result = np.empty((count,n,steps,3))
    for t in range(steps):
        command = plans[:,:,t].reshape(-1)
        _, _, _, done, info = env.step(command/4500-1)
        result[:,:,t] = np.column_stack([info["air"], env.state[:,0], env.state[:,2:].max(1)]).reshape(count,n,3)
    assert done and np.isfinite(result).all()
    np.testing.assert_allclose(result[:,:,:,0], plans, rtol=0, atol=1e-8)
    return result


def run_world(world):
    days = allowed_days()
    _, data = old.load_development(None)
    env = old.HistoryEnv({d:data[d] for d in days}, old.fast.FastDynamics(old.WORLDS[world]/"surrogate.pkl"))
    episodes = [(d,m) for d in days for m in range(5)]
    for seed in range(8):
        src = np.stack([native(a, seed, world, episodes) for a in ("full","frozen")])
        result = simulate(env, episodes, schedules(src[:,:,:,0]))
        np.testing.assert_allclose(result[:2], src, atol=1e-8, rtol=0)
        tmp = OUT/f"{world}_{seed}.partial.npz"
        np.savez_compressed(tmp, values=result, days=days, schedules=NAMES)
        tmp.replace(OUT/f"{world}_{seed}.npz")
        print("native and equal-volume paths verified", world, seed, flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    example = np.array([[[0., 8.]], [[5., 5.]]])
    np.testing.assert_allclose(schedules(example)[:,0], [[0,8],[5,5],[0,8],[4,4],[4,4]])
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run_world, old.WORLDS))
