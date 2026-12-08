"""Independently reconstruct flow redistribution targets, fits and interval estimates."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.getenv('E1334_OUT', root/'e1334'))
z = np.load(root/'e1287/inputs.npz')
order = np.argsort(z['days'])
dates = z['days'][order]


def assemble(which, stride):
    designs, outcomes = [], []
    zeros = 0
    for day in which:
        i = order[day]
        flow, state, exo = zdata[i]
        for u in range(7, 92, stride):
            row = flow[u-4:u+1].flatten().tolist()+exo[u-1].tolist()
            for j in (0, 2, 3, 4):
                row.extend((state[u, j], state[u, j]-state[u-1, j]))
            for k in range(u-4, u):
                row.extend(flow[k]-flow[u])
            row.append(sum(flow[u]))
            row.extend(flow[u, :4]-sum(flow[u])/5)
            designs.append(row)
            current = sum(flow[u])
            zones = sum(flow[u+k] for k in range(1, 5))/4
            total = sum(zones)
            weights = flow[u]/current if current else np.repeat(.2, 5)
            zeros += current == 0
            residual = zones-total*weights
            np.testing.assert_allclose(residual.sum(), 0, atol=1e-8)
            np.testing.assert_allclose(weights*total+residual, zones, rtol=0, atol=1e-9)
            outcomes.append([total-current, *residual])
    return np.array(designs), np.array(outcomes), zeros


zdata = list(zip(z['zone'], z['state'], z['exo']))
rows, zones = [], []
for f in range(3):
    start = 18+f*9
    train, test = list(range(1, start-2)), list(range(start, start+9))
    x, y, train_zeros = assemble(train, 1)
    xt, yt, test_zeros = assemble(test, 4)
    print('fold', f, 'zero total origins train/test', train_zeros, test_zeros)
    raw = np.load(out/f'fold{f}.npz')
    np.testing.assert_array_equal(raw['train'], dates[train])
    np.testing.assert_array_equal(raw['days'], np.repeat(dates[test], 22))
    np.testing.assert_array_equal(raw['u'], np.tile(range(7, 92, 4), 9))
    np.testing.assert_allclose(raw['truth'], yt, rtol=0, atol=1e-8)
    predictions = {'hold': np.zeros_like(yt)}
    prior = np.load(root/f'e1333/fold{f}.npz')
    np.testing.assert_array_equal(prior['fresh'], raw['raw'])
    for key in ('days', 'u', 'train', 'truth', 'hold'):
        np.testing.assert_array_equal(prior[key], raw[key])
    common = list(range(25, 42))+list(range(42, 63))
    designs = {'raw': list(range(42)), 'centered': common, 'restored': common+list(range(63, 67))}
    for name, cols in designs.items():
        design = x[:, cols]
        mu, sd = design.mean(0), design.std(0)
        sd[np.ptp(design, axis=0) == 0] = 1
        a = (design-mu)/sd
        offset = a.mean(0)
        a -= offset
        coeff = np.linalg.solve(a.T@a+np.eye(len(cols)), a.T@(y-y.mean(0)))
        predictions[name] = ((xt[:, cols]-mu)/sd-offset)@coeff+y.mean(0)
    for name, pred in predictions.items():
        np.testing.assert_allclose(raw[name], pred, rtol=0, atol=1e-7)
        np.testing.assert_allclose(pred[:, 1:].sum(1), 0, atol=1e-7)
        print('fold', f, name, 'zone 5 mean signed error', (pred-yt)[:, 5].mean())
        scores = abs(yt-pred).reshape(9, 22, 6).mean(1)
        for day, value in zip(dates[test], scores):
            rows.append([day, f, name, value[1:].mean(), value[0], value[5]])
            zones.append([day, f, name, *value[1:]])
keys = ['day', 'fold', 'model']
for filename, entries, metrics in [('daily.csv', rows, ['allocation', 'total', 'zone5']),
                                   ('zones.csv', zones, ['z1', 'z2', 'z3', 'z4', 'z5'])]:
    expected = pd.DataFrame(entries, columns=keys+metrics).set_index(keys).sort_index()
    actual = pd.read_csv(out/filename).set_index(keys).sort_index()
    pd.testing.assert_frame_equal(actual, expected, atol=1e-7, rtol=0)
    print(filename, expected.groupby('model').mean())
daily = pd.DataFrame(rows, columns=keys+['allocation', 'total', 'zone5'])
intervals = pd.read_csv(out/'intervals.csv').set_index(['metric', 'reference'])
starts = np.random.default_rng(0).integers(9, size=(3000, 3, 3))
idx = np.concatenate([9*f+(starts[:, f, j, None]+np.arange(3))%9 for f in range(3) for j in range(3)], axis=1)
assert len(intervals) == 9
for metric in ('allocation', 'total', 'zone5'):
    w = daily.pivot(index='day', columns='model', values=metric)
    for ref in ('restored', 'raw', 'hold'):
        v = (w.centered-w[ref]).values
        np.testing.assert_allclose(intervals.loc[metric, ref], [v.mean(), *np.percentile(v[idx].mean(1), [2.5, 97.5])], rtol=0, atol=1e-7)
        print(metric, ref, 'fold means', v.reshape(3, 9).mean(1), 'negative days', sum(v < 0))
