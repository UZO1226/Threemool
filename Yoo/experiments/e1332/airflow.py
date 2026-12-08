"""Forecast subsequent recorded airflow from past airflow and water quality."""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path('/home/jio/fcsrl_src/results')
METRICS = ('hour_mean', 'first_deviation')


def features(state, exo, zone, day, u):
    past = zone[day[:, None], u[:, None] + np.arange(-4, 0)]
    baseline = np.column_stack((past.reshape(len(day), -1), exo[day, u-1]))

    def quality(at):
        current = state[day, at][:, [0, 2, 3, 4]]
        previous = state[day, at-1][:, [0, 2, 3, 4]]
        return np.column_stack((current, current-previous))

    fresh = quality(u)
    step = zone[day, u].sum(1)-past[:, -1].sum(1)
    known = np.column_stack((baseline, step))
    return {
        'base': baseline,
        'fresh': np.column_stack((baseline, fresh)),
        'known': known,
        'known_fresh': np.column_stack((known, fresh)),
        'known_stale': np.column_stack((known, quality(u-4))),
    }



def targets(zone, day, u):
    total = zone.sum(axis=2)
    future = total[day[:, None], u[:, None] + np.arange(1, 5)]
    mean = future.mean(axis=1)
    return np.column_stack((mean-total[day, u-1], future[:, 0]-mean))


def smoke():
    rng = np.random.default_rng(1)
    s, e, q = [rng.normal(size=(1, 12, n)) for n in (5, 9, 5)]
    d, u = np.array([0]), np.array([7])
    expected = features(s, e, q, d, u)
    for mode, at in [('known_fresh', 7), ('known_stale', 3)]:
        v = s[0, at, [0, 2, 3, 4]]
        np.testing.assert_array_equal(expected[mode][0, 30:], np.r_[v, v-s[0, at-1, [0, 2, 3, 4]]])
    q[:, 7, 0] += 2
    changed = features(s, e, q, d, u)
    for name, before in expected.items():
        delta = np.zeros_like(before)
        if name.startswith('known'):
            delta[:, 29] = 2
        np.testing.assert_allclose(changed[name]-before, delta, atol=1e-12)
    s[:, 8:] += 1
    e[:, 7:] += 1
    q[:, 8:] += 1
    for name, x in features(s, e, q, d, u).items():
        np.testing.assert_array_equal(x, changed[name])
    ramp = np.broadcast_to(np.arange(12)[None, :, None], (1, 12, 5))
    np.testing.assert_array_equal(targets(ramp, d, u), [[17.5, -7.5]])


def run(out):
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    with np.load(ROOT/'e1287/inputs.npz') as z:
        order = np.argsort(z['days'])
        days, state, exo, zone = (z[key][order] for key in ('days', 'state', 'exo', 'zone'))
    rows = []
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
        predictions['hold_current'] = np.column_stack((x_test['known'][:, -1], np.zeros(len(truth))))
        np.savez_compressed(out/f'fold{fold}.npz', train=days[train], days=days[test_day],
                            u=test_u, truth=truth, **predictions)
        for name, pred in predictions.items():
            for day in np.unique(test_day):
                errors = (pred-truth)[test_day == day]
                rows.append((days[day], fold, name, *abs(errors).mean(0)))
    daily = pd.DataFrame(rows, columns=('day', 'fold', 'model', *METRICS))
    daily.to_csv(out/'daily.csv', index=False)
    starts = np.random.default_rng(0).integers(9, size=(3000, 3, 3))
    blocks = 9*np.arange(3)[None, :, None, None] + (starts[..., None]+np.arange(3))%9
    intervals = []
    for metric in METRICS:
        scores = daily.pivot(index='day', columns='model', values=metric).sort_index()
        conditional = scores.known_fresh-scores.known
        original = scores.fresh-scores.base
        contrasts = {
            'fresh_given_current': conditional,
            'fresh_vs_stale_given_current': scores.known_fresh-scores.known_stale,
            'fresh_vs_hold_current': scores.known_fresh-scores.hold_current,
            'fresh_without_current': original,
            'change_in_fresh_contrast': conditional-original,
        }
        for name, values in contrasts.items():
            delta = values.to_numpy()
            averages = delta[blocks.reshape(-1, 27)].mean(1)
            intervals.append((metric, name, delta.mean(), *np.quantile(averages, [.025, .975])))
    summary = pd.DataFrame(intervals, columns=['metric', 'contrast', 'mean', 'lo', 'hi'])
    summary.to_csv(out/'intervals.csv', index=False)
    print(daily.groupby('model')[list(METRICS)].mean().to_string())
    print(summary.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    if parser.parse_args().smoke:
        smoke()
    else:
        run(Path(os.getenv('E1332_OUT', ROOT/'e1332')))
