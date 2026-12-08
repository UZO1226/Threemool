"""Score three frozen airflow inputs against the same recorded DO3 outcome."""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path('/home/jio/fcsrl_src/results')
OUT = ROOT / 'e1365'
ARMS = ('A', 'H', 'M', 'P')
MODES = ('FF', 'LL')


def commands(actual, previous):
    return np.stack((actual, previous, previous - (actual - previous)))


def supported(arms, lower, upper):
    return (np.isfinite(arms) & (arms >= 0) & (arms >= lower) & (arms <= upper)).all(axis=(0, -1))


def forecast(state, delta, bias, cap):
    return np.clip(state + delta + bias, 0, cap)


def smoke():
    previous = np.array([[1., 2.], [1., 2.], [3., 2.], [1., 2.]])
    actual = np.array([[1., 2.], [3., 2.], [2., 2.], [1.5, 2.]])
    arms = commands(actual, previous)
    np.testing.assert_equal(arms[2], [[1., 2.], [-1., 2.], [4., 2.], [.5, 2.]])
    np.testing.assert_equal(supported(arms, [0., 0.], [3., 3.]), [True, False, False, True])
    np.testing.assert_equal(arms[:, 0], np.tile(previous[0], (3, 1)))
    assert forecast(2., 1., -1.5, 2.) == 1.5


def evaluate_fold(fold, raw):
    dates = raw['days']
    split = np.load(ROOT / f'e1322/fold{fold}.npz')
    ref = np.load(ROOT / f'e1362/fold{fold}.npz')
    np.testing.assert_array_equal(split['test'], ref['dates'])
    day = np.array([np.flatnonzero(dates == d).item() for d in split['test']])
    train = raw['zone'][np.isin(dates, split['train']), :-1]
    assert len(train) == len(split['train']) and split['train'].max() < split['test'].min()
    lower, upper = train.min(axis=(0, 1)), train.max(axis=(0, 1))
    t = np.arange(8, 92)
    np.testing.assert_array_equal(t, ref['t'])
    ix = day[:, None]
    state, exo = raw['state'][ix, t], raw['exo'][ix, t]
    truth = raw['state'][ix, t + 1, 4]
    previous = raw['zone'][ix, t - 1]
    arms = commands(raw['zone'][ix, t], previous)
    mask = supported(arms, lower, upper)
    banks, cap = joblib.load(ROOT / f'e1322/models{fold}.joblib')
    local = joblib.load(ROOT / f'e1326/models{fold}.joblib')['local'][2]
    pred = np.full((2, 4, *mask.shape), np.nan)
    rows = []
    for m, tree in enumerate((banks[1][4], local)):
        bias = ref['bias'][m, 1]
        for a, air in enumerate(arms):
            select = np.ones_like(mask) if a == 0 else mask
            if not select.any():
                continue
            x = np.column_stack((state[select], exo[select], air[select]/1000, previous[select]/1000))
            if m == 1:
                x = x[:, [*range(14), 18, 23]]
            pred[m, a][select] = forecast(state[..., 4][select], tree.predict(x), bias[select], cap[4])
        np.testing.assert_array_equal(pred[m, 0], ref['paths'][m, 1, :, 0, :, 0, 4])
        pred[m, 0, ~mask] = np.nan
        pred[m, 3, mask] = state[..., 4][mask]
        for d, date in enumerate(split['test']):
            errors = np.abs(pred[m, :, d][:, mask[d]] - truth[d, mask[d]])
            row = dict(fold=fold, date=date, mode=MODES[m], n=int(mask[d].sum()))
            for a, name in enumerate(ARMS):
                row[name] = errors[a].sum()
                if a:
                    delta = errors[0] - errors[a]
                    for label, flags in [('win', delta < 0), ('tie', delta == 0), ('loss', delta > 0)]:
                        row[name+'_'+label] = flags.sum()
            rows.append(row)
    np.savez_compressed(OUT / f'fold{fold}.npz', dates=dates[day], train=split['train'], t=t,
                        lower=lower, upper=upper, mask=mask, commands=arms, truth=truth,
                        pred=pred, modes=MODES, arms=ARMS)
    return rows


def evaluate():
    raw = np.load(ROOT / 'e1287/inputs.npz')
    OUT.mkdir(exist_ok=False)
    daily = pd.DataFrame([row for fold in range(3) for row in evaluate_fold(fold, raw)])
    daily.to_csv(OUT / 'daily.csv', index=False)
    starts = np.random.default_rng(0).integers(9, size=(3000, 3, 3))
    ix = (9*np.arange(3)[None, :, None, None] + (starts[..., None]+np.arange(3)) % 9).reshape(-1, 27)
    rows = []
    for mode, group in daily.groupby('mode'):
        n = group.n.to_numpy()
        den = n[ix].sum(1)
        for name in (*ARMS, 'A-M', 'A-H', 'A-P'):
            sums = group[name] if name in ARMS else group.A-group[name[-1]]
            values = sums.to_numpy()
            valid = den > 0
            ci = np.quantile(values[ix][valid].sum(1)/den[valid], [.025, .975]) if valid.any() else [np.nan]*2
            rows.append((mode, name, values.sum()/n.sum() if n.sum() else np.nan, *ci, (~valid).sum()))
    report = pd.DataFrame(rows, columns=['mode','measure','estimate','lo','hi','undefined'])
    report.to_csv(OUT / 'intervals.csv', index=False)
    print(report.to_string(index=False))


if __name__ == '__main__':
    smoke() if sys.argv[1:] == ['--smoke'] else evaluate()
