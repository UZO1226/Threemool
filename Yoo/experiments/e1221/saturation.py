"""Probe one-step NH4 predictions at sustained upper-bound transitions."""
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e1207'))
from replay import allowed_days, old
from darrow_env import action_to_air

OUT = Path(os.getenv('E1221_OUT', old.root / 'e1221'))
TABLES = Path(os.getenv('E1221_TABLES', HERE))


def last_split(model):
    thresholds = []
    for trees in model._predictors:
        for tree in trees:
            nodes = tree.nodes
            thresholds.extend(nodes['num_threshold'][(nodes['is_leaf'] == 0) & (nodes['feature_idx'] == 0)])
    return max(thresholds, default=np.nan)


def run(world, folder, days, records):
    dyn = old.fast.FastDynamics(folder / 'surrogate.pkl')
    env = old.HistoryEnv({day: records[day] for day in days}, dyn)
    episodes = [(day, member) for day in days for member in range(5)]
    env.reset(episodes)
    cap = dyn.hi[0]
    inputs, posts = [], []
    for t in range(env.T):
        action = env.historical_action()
        zone = action_to_air(action)[:, None] * env.x['frac'][:, t]
        inputs.append(np.column_stack([env.state, env.x['exo'][:, t], zone / 1000, env.prev_zone / 1000]))
        _, _, _, done, _ = env.step(action)
        posts.append(env.state[:, 0].copy())
    assert done and env.T == 95
    features = np.stack(inputs, axis=1)
    post = np.stack(posts, axis=1)
    measured = env.x['state'][:, :-1]
    sustain = (features[:, :, 0] == cap) & (post == cap)
    deltas = {k: np.full_like(post, np.nan) for k in
              ('native', 'measured', 'cap_native', 'cap_measured', 'mid_native', 'mid_measured')}
    rows = []
    for m in range(5):
        mask = env.member == m
        x = features[mask].reshape(-1, features.shape[-1]).copy()
        logged = measured[mask].reshape(-1, 5)
        model = dyn.models[m][0]
        split = last_split(model)
        for mode in deltas:
            query = x.copy()
            if 'measured' in mode:
                query[:, :5] = logged
            if mode.startswith('cap'):
                query[:, 0] = cap
            if mode.startswith('mid'):
                if not np.isfinite(split) or split >= cap:
                    continue
                query[:, 0] = (cap + split) / 2
            deltas[mode][mask] = model.predict(query).reshape(-1, env.T)
        keep = sustain[mask]
        n = int(keep.sum())
        date_count = int(keep.any(axis=1).sum())
        surviving = int((deltas['cap_measured'][mask][keep] >= 0).sum())
        observed = measured[mask, :, 0][keep]
        rows.append(dict(world=world, member=m, cap=cap, last_split=split, steps=n, dates=date_count,
                         persists=surviving, fraction=surviving/n if n else np.nan,
                         observed_mean=observed.mean() if n else np.nan,
                         observed_at_most_4=(observed <= 4).mean() if n else np.nan,
                         qualifies=date_count >= 5 and n > 0 and 2*surviving >= n))
    np.savez_compressed(OUT/f'{world}.npz', features=features, post=post, observations=measured,
                        day=[d for d,m in episodes], member=env.member, cap=cap, **deltas)
    return rows


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    _, records = old.load_development(None)
    rows = [row for world, folder in old.WORLDS.items() for row in run(world, folder, allowed_days(), records)]
    table = pd.DataFrame(rows)
    table.to_csv(TABLES/'members.csv', index=False)
    print(table.to_string(index=False))
    print('past148 qualifying members', int(table.query("world == 'past148'").qualifies.sum()), 'required 4')
