"""Forecast subsequent recorded airflow from past airflow and water quality."""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path('/home/jio/fcsrl_src/results')
METRICS = ('allocation', 'zone5')


def features(state, exo, zone, day, u):
    past = zone[day[:, None], u[:, None] + np.arange(-4, 1)]
    current = past[:, -1]
    total = current.sum(1, keepdims=True)
    quality = state[day, u][:, [0, 2, 3, 4]]
    change = quality-state[day, u-1][:, [0, 2, 3, 4]]
    shared = np.column_stack((exo[day, u-1], quality, change))
    centered = (past[:, :-1]-current[:, None]).reshape(len(day), 20)
    return np.column_stack((centered, total, shared))


def targets(zone, day, u):
    current = zone[day, u]
    total = current.sum(1, keepdims=True)
    shares = np.divide(current, total, out=np.full_like(current, 0.2, dtype=float), where=total != 0)
    future = zone[day[:, None], u[:, None]+np.arange(1, 5)].mean(1)
    future_total = future.sum(1, keepdims=True)
    return future-shares*future_total


def representative(candidates):
    distances = abs(candidates[:, None]-candidates[None, :]).sum(axis=2)
    costs = distances.sum(axis=1)
    return np.flatnonzero(costs <= costs.min()+1e-9)[0]


def smoke():
    toy = np.outer([0., 1., 2., 3., 100.], [1., -1., 0., 0., 0.])
    assert representative(toy) == 2
    toy[-1] *= 100
    assert representative(toy) == 2 and toy.mean(0)[0] > 1000
    toy[:] = 0
    assert representative(toy) == 0


def run(out):
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    with np.load(ROOT/'e1287/inputs.npz') as z:
        order = np.argsort(z['days'])
        days, state, exo, zone = (z[key][order] for key in ('days', 'state', 'exo', 'zone'))
    rows = []
    zones = []
    for fold, start in enumerate((18, 27, 36)):
        train = np.arange(1, start-2)
        fit_day = np.repeat(train, 85)
        fit_u = np.tile(np.arange(7, 92), len(train))
        test_day = np.repeat(np.arange(start, start+9), 22)
        test_u = np.tile(np.arange(7, 92, 4), 9)
        y = targets(zone, fit_day, fit_u)
        truth = targets(zone, test_day, test_u)
        x_test = features(state, exo, zone, test_day, test_u)
        x = features(state, exo, zone, fit_day, fit_u)
        scale = x.std(0)
        scale[np.ptp(x, axis=0) == 0] = 1
        mu = x.mean(0)
        model = Ridge(alpha=1, solver='svd').fit((x-mu)/scale, y)
        predictions = {'ridge': model.predict((x_test-mu)/scale), 'hold': np.zeros_like(truth)}
        near_dates, recent_dates, near_choices, recent_choices = [], [], [], []
        medoids, means, recent_medoids = [], [], []
        for query, u in zip(x_test, test_u):
            candidates = np.flatnonzero(fit_u == u)
            distances = np.square((x[candidates]-query)/scale).sum(1)
            near = candidates[np.argsort(distances, kind='stable')[:5]]
            recent = candidates[-5:][::-1]
            choice = representative(y[near])
            recent_choice = representative(y[recent])
            medoids.append(y[near[choice]])
            recent_medoids.append(y[recent[recent_choice]])
            means.append(y[near].mean(0))
            near_dates.append(days[fit_day[near]])
            recent_dates.append(days[fit_day[recent]])
            near_choices.append(choice)
            recent_choices.append(recent_choice)
        predictions.update(medoid=np.array(medoids), mean=np.array(means), recent=np.array(recent_medoids))
        np.savez_compressed(out/f'fold{fold}.npz', train=days[train], days=days[test_day],
                            u=test_u, truth=truth, near_dates=near_dates, recent_dates=recent_dates,
                            near_choice=near_choices, recent_choice=recent_choices, **predictions)
        for name, pred in predictions.items():
            for day in np.unique(test_day):
                errors = (pred-truth)[test_day == day]
                mae = abs(errors).mean(0)
                rows.append((days[day], fold, name, mae.mean(), mae[4]))
                zones.append((days[day], fold, name, *mae))
    daily = pd.DataFrame(rows, columns=('day', 'fold', 'model', *METRICS))
    daily.to_csv(out/'daily.csv', index=False)
    zone_table = pd.DataFrame(zones, columns=('day', 'fold', 'model', 'z1', 'z2', 'z3', 'z4', 'z5'))
    zone_table.to_csv(out/'zones.csv', index=False)
    starts = np.random.default_rng(0).integers(9, size=(3000, 3, 3))
    blocks = 9*np.arange(3)[None, :, None, None] + (starts[..., None]+np.arange(3))%9
    intervals = []
    for metric in METRICS:
        scores = daily.pivot(index='day', columns='model', values=metric).sort_index()
        for name in ('mean', 'recent', 'ridge', 'hold'):
            delta = (scores.medoid-scores[name]).to_numpy()
            averages = delta[blocks.reshape(-1, 27)].mean(1)
            intervals.append((metric, name, delta.mean(), *np.quantile(averages, [.025, .975])))
    summary = pd.DataFrame(intervals, columns=['metric', 'reference', 'mean', 'lo', 'hi'])
    summary.to_csv(out/'intervals.csv', index=False)
    print(daily.groupby('model')[list(METRICS)].mean().to_string())
    print(summary.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    if parser.parse_args().smoke:
        smoke()
    else:
        run(Path(os.getenv('E1335_OUT', ROOT/'e1335')))
