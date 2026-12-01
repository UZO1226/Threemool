"""Enumerate every locally admissible cut schedule for a finite simulated day."""
import argparse
from pathlib import Path
import sys

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e225"))
import feedback_pairs as f

FACTORS = np.array([.7, .8, .9, 1.])
TOL = np.array([.05 + 1e-12, 0., 0.])


def advance(env, model, floor, state, zone, episode, member, step, scale):
    exo = env.x["exo"][episode, step]
    command = f.command(model, state, exo, scale, floor)
    air = f.park.action_to_air(f.park.air_to_action(command))
    new_zone = air[:, None] * env.x["frac"][episode, step]
    new_state = env.dyn.step(state, exo, new_zone, zone, member)
    increment = np.column_stack([air / 4, new_state[:, 0], 15 * (new_state[:, 0] > 4),
                                 15 * (new_state[:, 2:].max(axis=1) > 2)])
    return new_state, new_zone, increment


def expand(env, model, floor, state, zone, episode, start):
    n = len(state)
    # Branch axes: visited state, proposed multiplier, predictive member.
    source = np.repeat(episode, 20)
    member = np.tile(np.arange(5), 4*n)
    scale = np.tile(np.repeat(FACTORS, 5), n)
    s, z = np.repeat(state, 20, axis=0), np.repeat(zone, 20, axis=0)
    total = np.zeros((len(s), 4))
    actual = env.member[episode, None]
    actual_idx = np.arange(n)[:, None]*20 + np.arange(4)*5 + actual
    for k in range(24):
        s, z, inc = advance(env, model, floor, s, z, source, member, start+k,
                            scale if k < 12 else 1.)
        total += inc
        if k == 11:
            middle = s[actual_idx], z[actual_idx], total[actual_idx]
    quality = total[:, 1:].reshape(n, 4, 5, 3).copy()
    quality[..., 0] /= 24
    safe = (quality - quality[:, 3:4] <= TOL).all(axis=(-2, -1))
    assert safe[:, 3].all()
    return safe, middle


def enumerate_paths(root, world, shard, smoke=False):
    dates, env, floor = f.inputs(root, world)
    dates = dates[shard::2]
    if smoke:
        dates = dates[:1]
    eps = [(d, m) for d in dates for m in range(5)]
    env.reset(eps)
    model = joblib.load(root/"e225/feedback.joblib")
    state, zone = env.state.copy(), env.prev_zone.copy()
    episode = np.arange(len(eps))
    code = np.zeros(len(eps), dtype=int)
    sums = np.zeros((len(eps), 4))
    archive = {"day": np.array([d for d, _ in eps]), "member": env.member}
    for level in range(6):
        descendants = []
        masks = []
        for i in range(0, len(state), 128):
            sl = slice(i, i+128)
            safe, (next_state, next_zone, inc) = expand(
                env, model, floor, state[sl], zone[sl], episode[sl], level*12)
            parent, action = np.nonzero(safe)
            descendants.append((episode[sl][parent], code[sl][parent]*4+action,
                                next_state[parent, action], next_zone[parent, action],
                                sums[sl][parent]+inc[parent, action]))
            masks.append(safe)
        archive[f"episode{level}"] = episode
        archive[f"code{level}"] = code
        archive[f"safe{level}"] = np.concatenate(masks)
        episode, code, state, zone, sums = (np.concatenate(items) for items in zip(*descendants))
        print(world, shard, "depth", level+1, "admissible paths", len(code), flush=True)
        if smoke and level == 0:
            # At reset compare all five true episodes with e226 independent two-arm branches.
            with np.load(root/f"e226/{world}/base{shard}.npz") as old:
                gap = old["values"][0,:5,:,1] - old["values"][0,:5,:,0]
            np.testing.assert_array_equal(masks[0][:,1], (gap <= TOL).all(axis=(1,2)))
            return
    for i in range(0, len(state), 512):
        sl = slice(i, i+512)
        s, z = state[sl], zone[sl]
        for t in range(72, 95):
            s, z, inc = advance(env, model, floor, s, z, episode[sl], env.member[episode[sl]], t, 1.)
            sums[sl] += inc
    sums[:, 1] /= 95
    archive.update(episode=episode, code=code, metrics=sums)
    output = root/"e227"/world
    output.mkdir(parents=True, exist_ok=True)
    path = output/f"tree{shard}.npz"
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, **archive)
    tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("world", choices=("raw", "refit"))
    p.add_argument("shard", type=int, choices=(0, 1))
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    enumerate_paths(a.root, a.world, a.shard, a.smoke)
