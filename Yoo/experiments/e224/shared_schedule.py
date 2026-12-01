"""Select a single hindsight multiplier profile across all five surrogate members."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e223"))
from search import inputs, metrics, replay, BINS, park

ALLOW = np.array([.05, 0., 0.])
WEIGHTS = np.array([20., .02, .02])


def rank(values, baseline):
    """Evaluate (day, candidate, planning member, metric) arrays."""
    excess = values[..., 1:] - baseline[:, None, :, 1:] - ALLOW
    feasible = (excess <= 1e-12).all(axis=(-1, -2))
    air = values[..., 0].mean(-1)
    penalty = air / baseline[:, None, :, 0].mean(-1) + np.maximum(excess.max(-2), 0) @ WEIGHTS
    return feasible, air, penalty


def run(root, world, shard):
    dates, env, floor = inputs(root, world)
    dest = root / "e224" / world / f"common{shard}.npz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    ix = np.arange(shard, len(dates), 2)
    dates = [dates[i] for i in ix]
    n = len(dates)
    row = np.arange(n)
    rng = [np.random.default_rng(224 + int(i)) for i in ix]
    def roll(multipliers, limit):
        return np.stack([metrics(replay(env, dates, member, multipliers, limit)) for member in range(5)], axis=2)
    ones = np.ones((n, 1, 8))
    baseline = roll(ones, None)[:, 0]
    mu, sd = np.full((n,8), .95), np.full((n,8), .12)
    best, cheapest = ones[:,0].copy(), ones[:,0].copy()
    cost, volume = np.full(n, np.inf), np.full(n, np.inf)
    checkpoints = []
    for i in range(16):
        noise = np.stack([g.normal(size=(32,8)) for g in rng])
        candidates = np.clip(mu[:,None] + sd[:,None]*noise, .4, 1.5)
        candidates[:,0], candidates[:,1] = best, cheapest
        valid, air, penalty = rank(roll(candidates, floor), baseline)
        order = np.argsort(penalty, axis=1, kind="stable")[:,:6]
        elite = candidates[row[:,None], order]
        mu, sd = elite.mean(1), elite.std(1)+.01
        j = order[:,0]
        update = penalty[row,j]<cost
        best[update] = candidates[row,j][update]
        cost = np.minimum(cost, penalty[row,j])
        supported = np.where(valid, air, np.inf)
        j = supported.argmin(1)
        update = supported[row,j]<volume
        cheapest[update] = candidates[row,j][update]
        volume = np.minimum(volume, supported[row,j])
        if i in (7,15):
            checkpoints.append(volume.copy())
            print(world, shard, i+1, "days with a feasible profile", np.isfinite(volume).sum(), "/", n, flush=True)
    found = np.isfinite(volume)
    selected = np.where(found[:,None], cheapest, best)
    history = np.stack([replay(env,dates,m,selected[:,None],floor)[:,0] for m in range(5)], axis=1)
    values = metrics(history)
    valid, air, _ = rank(values[:,None], baseline)
    np.testing.assert_array_equal(valid[:,0],found)
    np.testing.assert_allclose(air[found,0],volume[found],rtol=0,atol=1e-7)
    tmp=dest.with_suffix(".part.npz")
    np.savez_compressed(tmp,day=dates,selected=selected,base=baseline,found=found,
                        trace=history,checkpoints=checkpoints)
    tmp.replace(dest)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("world",choices=("raw","refit"))
    p.add_argument("shard",type=int,choices=(0,1))
    a=p.parse_args()
    run(a.root,a.world,a.shard)
