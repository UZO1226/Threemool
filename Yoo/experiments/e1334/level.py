"""Forecast subsequent recorded airflow from past airflow and water quality."""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path('/home/jio/fcsrl_src/results')
METRICS = ('allocation', 'total', 'zone5')


def features(state, exo, zone, day, u):
    past = zone[day[:, None], u[:, None] + np.arange(-4, 1)]
    current = past[:, -1]
    total = current.sum(1, keepdims=True)
    quality = state[day, u][:, [0, 2, 3, 4]]
    change = quality-state[day, u-1][:, [0, 2, 3, 4]]
    shared = np.column_stack((exo[day, u-1], quality, change))
    centered = (past[:, :-1]-current[:, None]).reshape(len(day), 20)
    common = np.column_stack((centered, total, shared))
    return {
        'centered': common,
        'restored': np.column_stack((common, current[:, :4]-total/5)),
        'raw': np.column_stack((past.reshape(len(day), 25), shared)),
    }


def targets(zone, day, u):
    current = zone[day, u]
    total = current.sum(1, keepdims=True)
    shares = np.divide(current, total, out=np.full_like(current, 0.2, dtype=float), where=total != 0)
    future = zone[day[:, None], u[:, None]+np.arange(1, 5)].mean(1)
    future_total = future.sum(1, keepdims=True)
    return np.column_stack((future_total-total, future-shares*future_total))


def smoke():
    d, u = np.array([0]), np.array([7])
    s = np.arange(60).reshape(1, 12, 5).astype(float)
    e = np.zeros((1, 12, 9))
    q = np.tile([1., 2., 3., 4., 0.], (1, 12, 1))
    before = features(s, e, q, d, u)
    shifted = q + np.array([1., 0., -1., 0., 0.])
    perturbed = features(s, e, shifted, d, u)
    np.testing.assert_array_equal(before['centered'], perturbed['centered'])
    for name in ('restored', 'raw'):
        assert np.any(before[name] != perturbed[name])
    a = perturbed['restored'][0]
    deviations = a[-4:]
    current = np.r_[deviations, -sum(deviations)] + a[20]/5
    reconstructed = np.vstack((a[:20].reshape(4, 5)+current, current))
    np.testing.assert_allclose(reconstructed, shifted[0, 3:8])
    q[:, 8:] *= 2
    np.testing.assert_allclose(targets(q, d, u), [[10, 0, 0, 0, 0, 0]])
    q[:, 8:, 2] -= 2
    q[:, 8:, 4] += 2
    np.testing.assert_allclose(targets(q, d, u), [[10, 0, 0, -2, 0, 2]])
    s[:, 8:] += 4
    e[:, 7:] += 1
    for mode, v in features(s, e, q, d, u).items():
        np.testing.assert_array_equal(v, before[mode])
    q[:, 7] = 0
    np.testing.assert_allclose(targets(q, d, u), [[20, -2, 0, 0, 4, -2]])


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
        predictions = {}
        for name, x in features(state, exo, zone, fit_day, fit_u).items():
            mu, sd = x.mean(0), x.std(0)
            sd[np.ptp(x, axis=0) == 0] = 1
            model = Ridge(alpha=1, solver='svd').fit((x-mu)/sd, y)
            predictions[name] = model.predict((x_test[name]-mu)/sd)
        predictions['hold'] = np.zeros_like(truth)
        np.savez_compressed(out/f'fold{fold}.npz', train=days[train], days=days[test_day],
                            u=test_u, truth=truth, **predictions)
        for name, pred in predictions.items():
            for day in np.unique(test_day):
                errors = (pred-truth)[test_day == day]
                mae = abs(errors).mean(0)
                rows.append((days[day], fold, name, mae[1:].mean(), mae[0], mae[5]))
                zones.append((days[day], fold, name, *mae[1:]))
    daily = pd.DataFrame(rows, columns=('day', 'fold', 'model', *METRICS))
    daily.to_csv(out/'daily.csv', index=False)
    zone_table = pd.DataFrame(zones, columns=('day', 'fold', 'model', 'z1', 'z2', 'z3', 'z4', 'z5'))
    zone_table.to_csv(out/'zones.csv', index=False)
    starts = np.random.default_rng(0).integers(9, size=(3000, 3, 3))
    blocks = 9*np.arange(3)[None, :, None, None] + (starts[..., None]+np.arange(3))%9
    intervals = []
    for metric in METRICS:
        scores = daily.pivot(index='day', columns='model', values=metric).sort_index()
        for name in ('restored', 'raw', 'hold'):
            delta = (scores.centered-scores[name]).to_numpy()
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
        run(Path(os.getenv('E1334_OUT', ROOT/'e1334')))
