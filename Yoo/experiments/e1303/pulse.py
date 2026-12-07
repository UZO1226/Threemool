"""Branch from the archived uniform-trim trajectory at every eligible start."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'e1287'))
from replay import Dynamics, models, root

OUT = Path(os.getenv('E1303_OUT', root / 'e1303'))
ARMS = ('U', 'P', 'S')
METRICS = ('nh4', 'max_do')
LIMITS = np.array([4., 2.])
HORIZON = 12
STARTS = 95 - HORIZON + 1


def quality(state):
    return np.stack((state[..., 0], state[..., 2:].max(axis=-1)), axis=-1)


def simulate(name, smoke):
    take = slice(0, 1) if smoke else slice(None)
    with np.load(root / 'e1287/inputs.npz') as inputs:
        state, exo, zone, days, blocks = [inputs[k][take] for k in ('state', 'exo', 'zone', 'days', 'blocks')]
    with np.load(root / f'e1287/{name}.npz') as ref:
        np.testing.assert_array_equal(ref['days'][take], days)
        factual = ref['factual'][take]
    with np.load(root / f'e1302/{name}.npz') as prior:
        np.testing.assert_array_equal(prior['days'][take], days)
        np.testing.assert_array_equal(prior['blocks'][take], blocks)
        uniform, shifted = prior['flows'][1:3, take]
        baseline, sustained = prior['states'][1:3, take]
    np.testing.assert_allclose(uniform.sum(-1), shifted.sum(-1), atol=1e-9, rtol=0)
    np.testing.assert_allclose(uniform, .982 * zone[:, :95])
    dyn = Dynamics(models[name])
    shape = (len(days), 5, STARTS)
    day, member, start = np.indices(shape).reshape(3, -1)
    initial = baseline[day, member, np.maximum(0, start-1)].copy()
    initial[start == 0] = state[day[start == 0], 0]
    initial_air = uniform[day, np.maximum(0, start-1)].copy()
    initial_air[start == 0] = zone[day[start == 0], 0]
    paths = np.empty((3, *shape, HORIZON, 2))
    for arm, label in enumerate(ARMS):
        current, last = initial, initial_air
        for lag in range(HORIZON):
            t = start + lag
            schedule = shifted if label == 'S' or (label == 'P' and lag == 0) else uniform
            air = schedule[day, t]
            raw = dyn.step(current, exo[day, t], air, last, member)
            current = np.maximum(0, state[day, t+1] + (raw - factual[day, member, t]))
            last = air
            if label == 'U':
                np.testing.assert_allclose(current, baseline[day, member, t], rtol=0, atol=1e-9)
            if label == 'S':
                np.testing.assert_allclose(current[start == 0], sustained[day[start == 0], member[start == 0], lag], atol=1e-9, rtol=0)
            paths[arm, ..., lag, :] = quality(current).reshape(*shape, 2)
    np.testing.assert_array_equal(paths[1, ..., 0, :], paths[2, ..., 0, :])
    # Check branch timing and lagged air using individual trees on selected trajectories.
    for d, m, anchor in [(0, 0, 0), (len(days)-1, 4, STARTS-1), (len(days)//2, 2, 37)]:
        for arm, duration in enumerate([0, 1, HORIZON]):
            current = baseline[d, m, anchor-1] if anchor else state[d, 0]
            previous = uniform[d, anchor-1] if anchor else zone[d, 0]
            for lag in range(HORIZON):
                t = anchor + lag
                action = (shifted if lag < duration else uniform)[d, t]
                features = np.r_[current, exo[d, t], action / 1000, previous / 1000][None]
                prediction = np.clip(current + [tree.predict(features)[0] for tree in dyn.models[m]], 0, dyn.hi)
                current = np.maximum(0, state[d, t+1] + (prediction - factual[d, m, t]))
                np.testing.assert_allclose(quality(current), paths[arm, d, m, anchor, lag], rtol=0, atol=1e-9)
                previous = action
    print(name, paths.shape, 'baseline, first step, sustained at zero, scalar checks passed', flush=True)
    if not smoke:
        with (OUT / f'{name}.npz').open('xb') as stream:
            np.savez_compressed(stream, days=days, blocks=blocks, arms=ARMS, quality=paths)


def report():
    effects, daily, endpoints = [], [], []
    for name in models:
        with np.load(OUT / f'{name}.npz') as result:
            q, blocks, days = [result[k] for k in ('quality', 'blocks', 'days')]
        assert q.shape == (3, 45, 5, STARTS, HORIZON, 2) and np.isfinite(q).all()
        events = (q > LIMITS).astype(int)
        minutes = events.sum(axis=4).mean(axis=(2, 3)) * 15
        rng = np.random.default_rng(0)
        draws = np.column_stack([rng.choice(ids, (3000, len(ids))) for ids in
                                 (np.flatnonzero(blocks == b) for b in np.unique(blocks))])
        for a, label in enumerate(ARMS):
            daily.extend((name, label, d, *row) for d, row in zip(days, minutes[a]))
        for a, b in [(1, 0), (2, 0), (2, 1)]:
            delta = minutes[a] - minutes[b]
            interval = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5], axis=0)
            for j, metric in enumerate(METRICS):
                effects.append((name, ARMS[a], ARMS[b], metric, delta[:, j].mean(), *interval[:, j]))
            for horizon in (1, 4, 12):
                level = (q[a, ..., horizon-1, :] - q[b, ..., horizon-1, :]).mean((0, 1, 2))
                occ = (events[a, ..., horizon-1, :] - events[b, ..., horizon-1, :]).mean((0, 1, 2))*100
                endpoints.extend((name, ARMS[a], ARMS[b], horizon, k, level[j], occ[j]) for j, k in enumerate(METRICS))
    for file, rows, columns in [
        ('effects', effects, 'model arm comparator metric minutes lo hi'),
        ('daily', daily, 'model arm day nh4_minutes max_do_minutes'),
        ('endpoints', endpoints, 'model arm comparator horizon metric mg_L occupancy_pp'),
    ]:
        table = pd.DataFrame(rows, columns=columns.split())
        table.to_csv(OUT / f'{file}.csv', index=False, mode='x')
        if file == 'effects':
            print(table.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=[*models, 'report'])
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.command == 'report':
        report()
    else:
        simulate(args.command, args.smoke)
