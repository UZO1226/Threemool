"""Evaluate feedback switching between the archived equal-volume stage allocations."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'e1287'))
from replay import Dynamics, models, root

OUT = Path(os.getenv('E1304_OUT', root / 'e1304'))
ARMS = ('L', 'U', 'B', 'N', 'D')
PAIRS = [('B', 'L'), ('B', 'U'), ('B', 'N'), ('B', 'D'), ('N', 'U'), ('D', 'U')]


def direction(arm, state):
    ammonia = state[..., 0] > 4
    oxygen = state[..., 2:].max(-1) > 2
    toward_aerobic = (arm != 'D') & ammonia & ~oxygen
    toward_front = (arm != 'N') & oxygen & ~ammonia
    return toward_aerobic.astype(np.int8) - toward_front.astype(np.int8)


def simulate(name, smoke):
    take = slice(0, 1) if smoke else slice(None)
    with np.load(root / 'e1287/inputs.npz') as z:
        days, blocks, state, exo, zone = [z[k][take] for k in ('days', 'blocks', 'state', 'exo', 'zone')]
    with np.load(root / f'e1287/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'][take], days)
        factual = z['factual'][take]
    with np.load(root / f'e1302/{name}.npz') as z:
        np.testing.assert_array_equal(z['days'][take], days)
        np.testing.assert_array_equal(z['blocks'][take], blocks)
        flows = z['flows'][:, take]
    # Table indices 0, 1, 2 correspond to signed direction -1, 0, +1.
    schedules = flows[[3, 1, 2]]
    np.testing.assert_allclose(schedules.sum(-1), np.broadcast_to(.982*zone[:, :95].sum(-1), schedules.shape[:-1]), atol=1e-9, rtol=0)
    dyn = Dynamics(models[name])
    shape = (3, len(days), 5)
    arm, day, member = np.indices(shape).reshape(3, -1)
    labels = np.array(ARMS[2:])[arm]
    current, previous = state[day, 0], zone[day, 0]
    paths = np.empty((*shape, 95, 5))
    commands = np.empty_like(paths)
    actions = np.empty((*shape, 95), dtype=np.int8)
    for t in range(95):
        choice = direction(labels, current)
        air = schedules[1 + choice, day, t]
        raw = dyn.step(current, exo[day, t], air, previous, member)
        current = np.maximum(0, state[day, t+1] + (raw-factual[day, member, t]))
        paths[..., t, :] = current.reshape(*shape, 5)
        commands[..., t, :] = air.reshape(*shape, 5)
        actions[..., t] = choice.reshape(shape)
        previous = air
    print(name, paths.shape, 'days', len(days), flush=True)
    if not smoke:
        with (OUT / f'{name}.npz').open('xb') as f:
            np.savez_compressed(f, arms=ARMS[2:], days=days, blocks=blocks, states=paths, flows=commands, directions=actions)


def report():
    daily, contrasts = [], []
    for name in models:
        with np.load(OUT / f'{name}.npz') as z:
            days, blocks, q, flows, actions = [z[k] for k in ('days', 'blocks', 'states', 'flows', 'directions')]
        with np.load(root / f'e1302/{name}.npz') as z:
            states = np.concatenate([z['states'][:2], q])
            ref_volume = z['flows'][:2].sum((2, 3))*.25
        with np.load(root / 'e1287/inputs.npz') as z:
            initial = np.broadcast_to(z['state'][None, :, None, :1], (*states.shape[:3], 1, 5))
        before = np.concatenate([initial, states[..., :-1, :]], axis=3)
        conflict = ((before[..., 0]>4) & (before[..., 2:].max(-1)>2)).mean((2, 3))*100
        volume = np.concatenate([ref_volume, flows.sum((3, 4)).mean(2)*.25])
        minutes = np.stack([(states[..., 0]>4).sum(3).mean(2), (states[..., 2:].max(-1)>2).sum(3).mean(2)], axis=-1)*15
        rng = np.random.default_rng(0)
        draws = np.column_stack([rng.choice(ii,(3000,len(ii))) for ii in
                                (np.flatnonzero(blocks == k) for k in np.unique(blocks))])
        for a, arm in enumerate(ARMS):
            for d, date in enumerate(days):
                dirs = actions[a-2, d] if a >= 2 else np.zeros((5,95), int)
                daily.append([name, arm, date, volume[a,d], *minutes[a,d], (dirs==1).mean()*100, (dirs==-1).mean()*100, conflict[a,d]])
        for arm, comp in PAIRS:
            a, b = ARMS.index(arm), ARMS.index(comp)
            delta = minutes[a]-minutes[b]
            ci = np.percentile(delta[draws].mean(1), [2.5,97.5], axis=0)
            for j, k in enumerate(('nh4', 'max_do')):
                contrasts.append([name, arm, comp, k, delta[:,j].mean(), *ci[:,j]])
    pd.DataFrame(daily, columns='model arm day volume nh4 max_do toward_aerobic_pct toward_front_pct conflict_pct'.split()).to_csv(OUT/'daily.csv', mode='x', index=False)
    table = pd.DataFrame(contrasts, columns='model arm comparator metric delta lo hi'.split())
    table.to_csv(OUT/'effects.csv', mode='x', index=False)
    print(table.to_string(index=False))


if __name__ == '__main__':
    test = np.zeros((4,5))
    test[:,0] = [4,5,4,5]
    test[:,4] = [2,2,3,3]
    for label, expected in [('B',[0,1,-1,0]), ('N',[0,1,0,0]), ('D',[0,0,-1,0])]:
        np.testing.assert_array_equal(direction(label,test),expected)
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=[*models, 'report'])
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.command == 'report':
        report()
    else:
        simulate(args.command, args.smoke)
