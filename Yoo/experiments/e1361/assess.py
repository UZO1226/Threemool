"""Decompose recorded-operation DO3 errors on fixed windows."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path('/home/jio/fcsrl_src/results')


def accumulate(start, measured, delta, cap):
    effective = np.clip(measured + delta, 0, cap) - measured
    return start[..., None] + effective.cumsum(axis=-1)


def smoke():
    observed = np.array([[1., 2., 0.]])
    trajectory = accumulate(observed[:, 0], observed, [[3., -4., 1.]], 2.)
    np.testing.assert_equal(trajectory, [[2., 0., 1.]])


def evaluate(out):
    raw = np.load(ROOT / 'e1287/inputs.npz')
    order = np.argsort(raw['days'])
    state, flow, exo, dates = [raw[k][order] for k in ('state', 'zone', 'exo', 'days')]
    out.mkdir(exist_ok=False)
    rows = []
    for fold in range(3):
        saved = np.load(ROOT / f'e1360/fold{fold}.npz')
        bank, cap = joblib.load(ROOT / f'e1322/models{fold}.joblib')
        local = joblib.load(ROOT / f'e1326/models{fold}.joblib')['local']
        d = np.arange(18 + 9 * fold, 27 + 9 * fold)[:, None, None]
        time = saved['t'][:, None] + np.arange(4)
        np.testing.assert_equal(dates[d.ravel()], saved['dates'])
        obs = state[d, time]
        truth = state[d, time + 1, 4]
        start = obs[:, :, 0, 4]
        features = np.concatenate((obs, exo[d,time], flow[d,time]/1000, flow[d,time-1]/1000), axis=-1)
        features = features.reshape(-1, 24)
        accumulated = []
        for mode, tree, inputs in [('FF', bank[1][4], features),
                                   ('LL', local[2], features[:, [*range(14), 18, 23]])]:
            index = list(saved['models']).index(mode)
            recursive = saved['paths'][:, index, 0, :, :, 4]
            delta = tree.predict(inputs).reshape(truth.shape)
            diagnostic = accumulate(start, obs[..., 4], delta, cap[4])
            accumulated.append(diagnostic)
            np.testing.assert_allclose(diagnostic[..., 0], recursive[..., 0], atol=1e-12, rtol=0)
            residual = diagnostic - truth
            feedback = recursive - diagnostic
            values = dict(mae_P=abs(start[..., None]-truth), mae_A=abs(residual),
                          mae_R=abs(recursive-truth), observed_residual=residual,
                          feedback=feedback, outside=(diagnostic<0)|(diagnostic>cap[4]))
            values['A_minus_P'] = values['mae_A'] - values['mae_P']
            values['R_minus_A'] = values['mae_R'] - values['mae_A']
            for key, array in values.items():
                for day, per_horizon in zip(saved['dates'], array.mean(axis=1)):
                    for h, value in enumerate(per_horizon, 1):
                        rows.append((fold, day, mode, h*15, key, value))
        np.savez_compressed(out/f'fold{fold}.npz', dates=saved['dates'], t=saved['t'],
                            modes=['FF','LL'], diagnostic=np.stack(accumulated, axis=1))
    daily = pd.DataFrame(rows, columns=['fold','date','mode','minutes','metric','value'])
    daily.to_csv(out/'daily.csv', index=False)
    starts = np.random.default_rng(0).integers(9, size=(3000,3,3))
    indices = ((starts[..., None]+np.arange(3))%9+9*np.arange(3)[None,:,None,None]).reshape(-1,27)
    records = []
    for keys, group in daily.groupby(['mode','minutes','metric']):
        values = group.sort_values(['fold','date']).value.to_numpy()
        interval = np.quantile(values[indices].mean(axis=1), [.025,.975])
        records.append((*keys, values.mean(), *interval, *values.reshape(3,9).mean(axis=1)))
    report = pd.DataFrame(records, columns=['mode','minutes','metric','mean','lo','hi','fold0','fold1','fold2'])
    report.to_csv(out/'intervals.csv', index=False)
    print(report[report.minutes==60].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=ROOT/'e1361')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.smoke:
        smoke()
    else:
        evaluate(args.out)
