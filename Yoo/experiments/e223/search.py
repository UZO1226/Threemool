"""Search and replay retrospective block schedules with the pinned DARROW dynamics."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e193"))
import simulate as park

BINS = [2., 3., 3.5, 4., 5.]
METRICS = ["air", "nh", "nh_minutes", "do_minutes"]


def inputs(root, world, exact=False):
    choices = park.choices
    _, prep = choices.folds.paths(root / "e139/main", 108)
    splits, days = choices.folds.load_days(prep / "data.pkl")
    assert len(splits["train"]) == 108
    nh = np.concatenate([days[d]["state"][:, 0] for d in splits["train"]])
    air = np.concatenate([days[d]["air"] for d in splits["train"]])
    bands = np.searchsorted(BINS, nh)
    floor = np.array([np.quantile(air[bands == b], .05) for b in range(6)])
    dates = pd.read_csv(HERE.parent / "e211/dates.csv").query("prefix==108 and replay_free").day.tolist()
    assert dates == sorted(set(dates)) and len(dates) == 34 and set(dates) <= set(splits["val"])
    cls = choices.trial.fast.Dynamics if exact else choices.trial.fast.FastDynamics
    dyn = cls((prep if world == "raw" else root / "e198/prefix108") / "surrogate.pkl")
    return dates, choices.trial.fast.BatchEnv({d: days[d] for d in dates}, dyn), floor


def replay(env, dates, member, multipliers, floor=None, fixed=None, local=False):
    nd, pop, _ = multipliers.shape
    obs = env.reset([(d, member) for d in dates for _ in range(pop)])
    history = []
    for t in range(env.T):
        record = env.x["air"][:, t]
        flow = record * multipliers[:, :, t//12].reshape(-1) if fixed is None else fixed[:, t]
        if floor is not None:
            flow = np.maximum(flow, floor[np.searchsorted(BINS, obs[:, 0])])
        if local:
            record_zone = park.action_to_air(park.air_to_action(record))[:, None] * env.x["frac"][:, t]
            other = env.dyn.step(env.state, env.x["exo"][:, t], record_zone, env.prev_zone, env.member)[:, 0]
        obs, _, _, done, info = env.step(park.air_to_action(np.clip(flow, 0., 9000.)))
        cols = [info["air"], env.state[:, 0], env.state[:, 2:].max(1)]
        if local:
            cols.append(other)
        history.append(np.stack(cols, axis=-1))
    assert done
    return np.stack(history, axis=1).reshape(nd, pop, env.T, len(cols))


def metrics(history):
    air, nh, do = history[..., 0], history[..., 1], history[..., 2]
    return np.stack([air.sum(-1)/4, nh.mean(-1), 15*(nh > 4).sum(-1), 15*(do > 2).sum(-1)], axis=-1)


def search(root, world, member, generations):
    dates, env, floor = inputs(root, world)
    out = root / "e223" / world
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"m{member}_g{generations}.npz"
    if dest.exists():
        return
    n = len(dates)
    rows = np.arange(n)
    one = np.ones((n, 1, 8))
    record = replay(env, dates, member, one)
    base = metrics(record)[:, 0]
    mu, sd = np.full((n, 8), .92), np.full((n, 8), .15)
    incumbent = one[:, 0].copy()
    feasible = incumbent.copy()
    cost, volume = np.full(n, np.inf), np.full(n, np.inf)
    rng = np.random.default_rng(223 + member)
    checkpoints = []
    for i in range(generations):
        cand = np.clip(mu[:, None] + sd[:, None] * rng.normal(size=(n, 48, 8)), .4, 1.5)
        cand[:, 0], cand[:, 1] = incumbent, feasible
        values = metrics(replay(env, dates, member, cand, floor))
        excess = values[..., 1:] - base[:, None, 1:] - [.05, 0., 0.]
        valid = (excess <= 1e-12).all(-1)
        penalty = values[..., 0]/base[:, None, 0] + np.maximum(excess, 0) @ [20., .02, .02]
        order = np.argsort(penalty, axis=1, kind="stable")[:, :8]
        elites = cand[rows[:, None], order]
        mu, sd = elites.mean(1), elites.std(1) + .01
        idx = order[:, 0]
        improved = penalty[rows, idx] < cost
        incumbent[improved] = cand[rows, idx][improved]
        cost = np.minimum(cost, penalty[rows, idx])
        volumes = np.where(valid, values[..., 0], np.inf)
        idx = volumes.argmin(1)
        improved = volumes[rows, idx] < volume
        feasible[improved] = cand[rows, idx][improved]
        volume = np.minimum(volume, volumes[rows, idx])
        if (i+1) in (8, 16, 32):
            checkpoints.append(volume.copy())
            print(world, member, i+1, "feasible", np.isfinite(volume).sum(), "/", n, flush=True)
    found = np.isfinite(volume)
    best = np.where(found[:, None], feasible, incumbent)
    chosen = replay(env, dates, member, best[:, None], floor, local=True)[:, 0]
    np.testing.assert_allclose(metrics(chosen)[found, 0], volume[found], atol=1e-7, rtol=0)
    baseline_air, chosen_air = record[:, 0, :, 0], chosen[..., 0]
    down = replay(env, dates, member, one, fixed=np.minimum(baseline_air, chosen_air))[:, 0]
    up = replay(env, dates, member, one, fixed=np.maximum(baseline_air, chosen_air))[:, 0]
    tmp = dest.with_suffix(".part.npz")
    np.savez_compressed(tmp, day=dates, member=member, floor=floor, best=best, found=found,
                        record=record[:, 0], chosen=chosen, down=down, up=up,
                        checkpoints=np.stack(checkpoints))
    tmp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("world", choices=("raw", "refit"))
    p.add_argument("member", type=int, choices=range(5))
    p.add_argument("generations", type=int, choices=(16, 32), default=16, nargs="?")
    a = p.parse_args()
    search(a.root, a.world, a.member, a.generations)
