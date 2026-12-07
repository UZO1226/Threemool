"""Compare five first commands from identical measured states until the end of the day."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import subprocess
from pathlib import Path
import argparse
import os
import pickle
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e174'))
import closed_loop as ctl
from history import fast, base, load_development, prep, root
from risk import FastRate, slow_rates
from leaf_table import LeafTable

OFFSETS = np.array([0., -.125, .125, -.25, .25])
STARTS = (0, 24, 48, 72)
WORLDS = {'v11': prep / 'surrogate.pkl', 'past148': root / 'e139/main/prefix148/prepared/surrogate.pkl'}
OUTPUT = Path(os.environ.get('E1251_OUT', root / 'e1251'))


def initialize():
    global dates, records, policy, risk, original_rates, shield_model
    torch.set_num_threads(1)
    base.DeviceConfig().select_device(-1)
    split, records = load_development(None)
    dates = split['train'][148:161] + split['train'][168:188]
    assert len(dates) == 33 and dates == sorted(set(dates))
    policy = base.common.make_agent('fcsrl', 0, prep, base.common.config(66))
    policy.load(root / 'e50/main/runs/fcsrl/seed_0/model_final')
    with (root / 'e155/main/risk_s0.pkl').open('rb') as stream:
        original_rates = pickle.load(stream)
    risk = FastRate(original_rates)
    shield_model = fast.Dynamics(WORLDS['v11'])
    for row in shield_model.models:
        for i, model in enumerate(row):
            row[i] = LeafTable(model)


def candidates(obs):
    raw = policy.act_det(obs)[:, 0]
    actions = np.clip(raw[:, None] + OFFSETS, -1, 1)
    features = np.column_stack((np.repeat(obs, 5, axis=0), actions.ravel()))
    scores = risk.predict(features).sum(1).reshape(actions.shape)
    return actions, scores.argmin(1)


def reset(env, episodes, t):
    env.reset(episodes)
    env.t = t
    env.state = env.x['state'][:, t].copy()
    env.prev_zone = env.x['zone'][:, max(t-1, 0)].copy()
    env.prev_air = env.x['air'][:, max(t-1, 0)].copy()
    return env.obs()


@torch.no_grad()
def simulate(task):
    world, start, smoke = task
    days = dates[:1] if smoke else dates
    episodes = list(product(days, range(5)))
    env = fast.BatchEnv({d: records[d] for d in days}, fast.FastDynamics(WORLDS[world]))
    obs = reset(env, episodes, start)
    proposals, baseline = candidates(obs)
    shield = ctl.brake(shield_model)
    first = np.stack([shield(obs, a, env)[0] for a in proposals.T], axis=1)
    if smoke:
        slow = ctl.brake(fast.Dynamics(WORLDS['v11']))
        for i in range(5):
            np.testing.assert_allclose(first[:, i], slow(obs, proposals[:, i], env)[0], atol=1e-12, rtol=0)
        x = np.column_stack((np.repeat(obs, 5, axis=0), proposals.ravel()))
        np.testing.assert_array_equal(baseline, slow_rates(original_rates, x).sum(1).reshape(-1,5).argmin(1))
    owners, unique_actions, mapping = [], [], np.empty(first.shape, dtype=int)
    for row, actions in enumerate(first):
        keys, inverse = np.unique(actions, return_inverse=True)
        mapping[row] = len(owners) + inverse
        owners.extend([episodes[row]] * len(keys))
        unique_actions.extend(keys)
    obs = reset(env, owners, start)
    shield = ctl.brake(shield_model)
    action = np.asarray(unique_actions)
    length = min(env.T-start, 2) if smoke else env.T-start
    paths = np.empty((len(owners), length, 3))
    for k in range(length):
        if k:
            proposals_now, selected = candidates(obs)
            action, _ = shield(obs, proposals_now[np.arange(len(obs)), selected], env)
        obs, _, _, done, info = env.step(action)
        paths[:, k] = np.column_stack((info['air'], env.state[:, 0], env.state[:, 2:].max(1)))
    assert np.isfinite(paths).all() and (smoke or done)
    target = OUTPUT / f'{world}_{start}.npz'
    if not smoke:
        temp = target.with_suffix('.part.npz')
        np.savez_compressed(temp, day=days, proposals=proposals, baseline=baseline,
                            first=first, mapping=mapping, paths=paths)
        temp.replace(target)
    print('verified' if smoke else 'completed', world, start, len(owners), length, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['check', 'run', 'partition'])
    parser.add_argument('--world', choices=list(WORLDS))
    parser.add_argument('--start', type=int, choices=STARTS)
    args = parser.parse_args()
    if args.mode == 'run':
        OUTPUT.mkdir(exist_ok=False, parents=True)
        jobs = [[sys.executable, __file__, 'partition', '--world', w, '--start', str(t)]
                for w, t in product(WORLDS, STARTS)]
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            results = [pool.submit(subprocess.run, job, check=True) for job in jobs]
            for result in results:
                result.result()
    else:
        initialize()
        if args.mode == 'check':
            simulate(('past148', 48, True))
        else:
            simulate((args.world, args.start, False))
