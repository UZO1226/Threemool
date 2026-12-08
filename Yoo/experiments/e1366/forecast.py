"""Evaluate a calibrated airflow increment on recorded DO3 outcomes."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path('/home/jio/fcsrl_src/results')
METHODS = ('I', 'B', 'T', 'P', 'I1')
MODES = ('FF', 'LL')


def gain(x, y):
    nonzero = x != 0
    if not nonzero.any():
        return 0.
    ratio = y[nonzero] / x[nonzero]
    order = np.argsort(ratio)
    weight = abs(x[nonzero][order]).cumsum()
    return np.clip(ratio[order[weight.searchsorted(weight[-1]/2)]], 0., 1.)


def components(actual, held, current):
    return np.stack([actual-held, held-current, actual-current])


def smoke():
    for target, expected in [([0., 1.], 0.), ([-2., -3.], 0.), ([3., 4.], 1.)]:
        assert gain(np.ones(2), np.array(target)) == expected
    assert gain(np.zeros(2), np.ones(2)) == 0.
    assert gain(np.array([1.,-2.]), np.array([0.,-1.])) == .5
    changes = components(np.array([2.]), np.array([.25]), np.array([1.]))
    np.testing.assert_equal(changes[0]+changes[1], changes[2])


def outputs(tree, mode, s, e, q, last):
    t = np.arange(4, 92)
    water = s[:,t,4]
    predictions = []
    for air in (q[:,t], q[:,t-1]):
        x = np.concatenate([s[:,t], e[:,t], air/1000, q[:,t-1]/1000], axis=-1)
        if mode == 'LL':
            x = x[..., [*range(14),18,23]]
        predictions.append(water + tree.predict(x.reshape(-1,x.shape[-1])).reshape(water.shape))
    residual = s[:,t+1,4] - np.clip(predictions[0], 0, last)
    bias = np.lib.stride_tricks.sliding_window_view(residual[:,:-1], 4, axis=1).mean(-1)
    return np.clip(np.array(predictions)[:,:,4:] + bias, 0, last)


def evaluate_fold(f, raw, dest):
    dates = raw['days']
    split = np.load(ROOT / f'e1322/fold{f}.npz')
    order = np.argsort(dates)
    first = int(np.flatnonzero(dates[order] == split['test'][0]).item())
    days = order[first-2:first+9]
    assert max(split['train']) < dates[days[0]]
    np.testing.assert_array_equal(dates[days[2:]], split['test'])
    stored = np.load(ROOT / f'e1365/fold{f}.npz')
    np.testing.assert_array_equal(stored['dates'], split['test'])
    s, e, q = (raw[k][days] for k in ('state','exo','zone'))
    current, truth = s[:,8:92,4], s[:,9:93,4]
    banks, cap = joblib.load(ROOT / f'e1322/models{f}.joblib')
    local = joblib.load(ROOT / f'e1326/models{f}.joblib')['local'][2]
    mask = stored['mask']
    pairs, weights, forecasts, rows = [], [], [], []
    for m, (mode, tree) in enumerate(zip(MODES, (banks[1][4], local))):
        pair = outputs(tree, mode, s, e, q, cap[4])
        for index in (0, 1):
            np.testing.assert_array_equal(pair[index,2:][mask],stored['pred'][m,index][mask])
        np.testing.assert_array_equal(current[2:][mask],stored['pred'][m,3][mask])
        x = components(*pair, current)
        g = np.array([gain(v[:2], (truth-current)[:2]) for v in x])
        pred = np.concatenate([current[None,2:] + g[:,None,None]*x[:,2:],
                               current[None,2:], (current+x[0])[None,2:]])
        pairs.append(pair)
        weights.append(g)
        forecasts.append(pred)
        for j, date in enumerate(split['test']):
            for group, keep in [('all', np.ones(84,bool)), ('in', mask[j]), ('out', ~mask[j])]:
                row = dict(fold=f, date=date, mode=mode, group=group, n=keep.sum())
                for name, values in zip(METHODS, pred):
                    row[name] = np.abs(values[j,keep]-truth[2+j,keep]).sum()
                rows.append(row)
    np.savez_compressed(dest / f'fold{f}.npz', dates=dates[days], t=np.arange(8,92), cap=cap[4],
                        pair=pairs, current=current, truth=truth, weights=weights, pred=forecasts,
                        mask=mask, methods=METHODS, modes=MODES)
    return rows


def run(dest):
    raw = np.load(ROOT / 'e1287/inputs.npz')
    dest.mkdir(exist_ok=False)
    daily = pd.DataFrame([row for f in range(3) for row in evaluate_fold(f,raw,dest)])
    daily.to_csv(dest/'daily.csv', index=False)
    starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
    ix = (np.arange(3)[None,:,None,None]*9+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    rows = []
    for (mode, group), table in daily.groupby(['mode','group']):
        n = table.n.to_numpy()
        den = n[ix].sum(1)
        for measure in (*METHODS, 'I-P','I-B','I-T','I-I1'):
            col = table[measure] if measure in METHODS else table.I-table[measure[2:]]
            values = col.to_numpy()
            valid = den > 0
            ci = np.quantile(values[ix][valid].sum(1)/den[valid],[.025,.975]) if valid.any() else [np.nan]*2
            rows.append((mode,group,measure,n.sum(),values.sum()/n.sum() if n.sum() else np.nan,*ci))
    report = pd.DataFrame(rows,columns=['mode','group','measure','n','estimate','lo','hi'])
    report.to_csv(dest/'intervals.csv',index=False)
    print(report[report.group=='all'].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=ROOT/'e1366')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.smoke:
        smoke()
    else:
        run(args.out)
