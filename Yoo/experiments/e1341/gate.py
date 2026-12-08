"""Replay ammonia-gated hourly airflow and a matched daily volume control."""
import argparse
import os
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'e30'))
from surrogate_dw import features

ROOT = Path('/home/jio/fcsrl_src/results')
OUT = Path(os.environ.get('E1341_OUT', ROOT / 'e1341'))
ARMS = ('hold', 'water', 'cuts', 'gate', 'uniform', 'logged')
MODELS = ('tree', 'anchored')


def gate_commands(hold, water, nh4):
    cut = water.sum(axis=1) < hold.sum(axis=1)
    choice = cut | (nh4 > 4)
    return np.where(cut[:, None], water, hold), np.where(choice[:, None], water, hold)


def rollout(models, upper, state, env, air, previous, oxygen=None):
    steps = []
    for h in range(4):
        x = features(state, env[:, h], air[:, h], previous)
        delta = np.column_stack([model.predict(x) for model in models])
        state = np.clip(state + delta, 0., upper)
        if oxygen is not None:
            state[:, 4] = oxygen[:, h]
        steps.append(state)
        previous = air[:, h]
    return np.stack(steps, axis=1)


def minutes(states):
    return np.stack(((states[..., 0] > 4).sum(-1),
                     (states[..., 2:].max(-1) > 2).sum(-1)), axis=-1) * 15


def smoke():
    hold = np.ones((4, 5))
    water = hold * np.array([.5, 1.5, 1.5, 1.5])[:, None]
    cuts, gate = gate_commands(hold, water, np.array([0, 3.9, 4., 4.1]))
    np.testing.assert_equal(cuts[:, 0], [.5, 1., 1., 1.])
    np.testing.assert_equal(gate[:, 0], [.5, 1., 1., 1.5])


def run():
    OUT.mkdir(exist_ok=False)
    daily_rows, support_rows, activation = [], [], []
    with np.load(ROOT / 'e1287/inputs.npz') as source:
        order = source['days'].argsort()
        days, state, exo, flow = [source[k][order] for k in ('days', 'state', 'exo', 'zone')]
    for fold in range(3):
        with np.load(ROOT / f'e1340/fold{fold}.npz') as frozen:
            dates, u = frozen['dates'], frozen['u']
            water = frozen['commands'][2]
        d = days.searchsorted(dates)
        times = u[:, None] + np.arange(1, 5)
        hold = flow[d, u]
        nh4 = state[d, u, 0]
        cuts, gate = gate_commands(hold, water, nh4)
        uniform = np.empty_like(hold)
        change = water.sum(1) - hold.sum(1)
        for date in np.unique(dates):
            take = dates == date
            uniform[take] = hold[take] * (gate[take].sum() / hold[take].sum())
            activation.append((fold, date, take.sum(), (nh4[take]>4).sum(),
                               (change[take]<0).sum(), ((nh4[take]>4)&(change[take]>0)).sum(),
                               ((nh4[take]<=4)&(change[take]>0)).sum()))
        schedules = [np.repeat(a[:, None], 4, axis=1) for a in (hold, water, cuts, gate, uniform)]
        schedules.append(flow[d[:, None], times])
        air = np.stack(schedules)
        initial, environment = state[d, u+1], exo[d[:, None], times]
        banks, upper = joblib.load(ROOT / f'e1322/models{fold}.joblib')
        with np.load(ROOT / f'e1332/fold{fold}.npz') as frozen:
            training = flow[days.searchsorted(frozen['train'])]
        low, high = training.min((0, 1)), training.max((0, 1))
        paths = []
        for i, schedule in enumerate(air):
            args = banks[1], upper, initial, environment, schedule, hold
            tree = rollout(*args)
            if i == 0:
                reference = tree
            oxygen = np.maximum(0, initial[:, 4:5] + (tree[..., 4] - reference[..., 4]))
            paths.append(np.stack((tree, rollout(*args, oxygen))))
            outside = ((schedule < low) | (schedule > high)).any((1, 2))
            support_rows.append((fold, ARMS[i], len(u), outside.sum()))
        paths = np.stack(paths)
        np.savez_compressed(OUT/f'fold{fold}.npz', dates=dates, u=u, nh4_at_u=nh4, air=air,
                            paths=paths, arms=ARMS, models=MODELS)
        scores, volumes = minutes(paths), air.sum((2, 3)) / 4
        for date in np.unique(dates):
            take = dates == date
            for a, arm in enumerate(ARMS):
                for m, model in enumerate(MODELS):
                    daily_rows.append((fold, date, arm, model, *scores[a,m,take].mean(0),
                                       volumes[a,take].mean()))
    daily = pd.DataFrame(daily_rows, columns='fold date arm model nh4 do volume'.split())
    daily.to_csv(OUT/'daily.csv', index=False)
    pd.DataFrame(support_rows, columns='fold arm windows outside'.split()).to_csv(OUT/'support.csv', index=False)
    pd.DataFrame(activation, columns='fold date windows high cuts admitted blocked'.split()).to_csv(OUT/'activation.csv', index=False)
    starts = np.random.default_rng(0).integers(9, size=(3000, 3, 3))
    indices = (9*np.arange(3)[None,:,None,None] + (starts[...,None]+np.arange(3))%9).reshape(-1,27)
    rows = []
    for model, metric in [('tree','nh4'),('anchored','nh4'),('tree','do'),('anchored','do'),('common','volume')]:
        source_model = 'tree' if model == 'common' else model
        frame = daily[daily.model == source_model].pivot(index=['fold','date'], columns='arm', values=metric)
        for baseline in ('logged','uniform','hold','water','cuts'):
            delta = (frame.gate - frame[baseline]).to_numpy()
            lo, hi = np.quantile(delta[indices].mean(1), [.025,.975])
            rows.append((model,metric,baseline,delta.mean(),lo,hi))
    table = pd.DataFrame(rows,columns='model metric baseline mean lo hi'.split())
    table.to_csv(OUT/'intervals.csv',index=False)
    print(table.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    smoke() if parser.parse_args().smoke else run()
