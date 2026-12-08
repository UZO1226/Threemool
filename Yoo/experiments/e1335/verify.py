"""Independent same-clock neighbor search, fits and date-block checks."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.getenv('E1335_OUT', root/'e1335'))
src = np.load(root/'e1287/inputs.npz')
order = np.argsort(src['days'])
days, flow, exo, state = [src[key][order] for key in ('days', 'zone', 'exo', 'state')]


def example(d, u):
    now = flow[d, u]
    x = [sum(now), *exo[d, u-1]]
    for j in (0, 2, 3, 4):
        x.extend((state[d, u, j], state[d, u, j]-state[d, u-1, j]))
    for row in flow[d, u-4:u]:
        x.extend(row-now)
    future = sum(flow[d, u+h] for h in range(1, 5))/4
    p = now/sum(now) if sum(now) else np.full(5, 0.2)
    return x, future-p*sum(future)


def choose(vectors):
    scores = [sum(sum(abs(a-b)) for b in vectors) for a in vectors]
    return next(i for i, value in enumerate(scores) if value-min(scores) <= 1e-9)


daily, zones = [], []
for f in range(3):
    start = 18+9*f
    train = list(range(1, start-2))
    test = list(range(start, start+9))
    train_rows = [example(d, u) for d in train for u in range(7, 92)]
    x, y = map(np.array, zip(*train_rows))
    mu, sd = x.mean(0), x.std(0)
    sd[np.ptp(x, axis=0) == 0] = 1
    a = (x-mu)/sd
    offset = a.mean(0)
    a -= offset
    beta = np.linalg.solve(a.T@a+np.eye(a.shape[1]), a.T@(y-y.mean(0)))
    raw = np.load(out/f'fold{f}.npz')
    prev = np.load(root/f'e1334/fold{f}.npz')
    np.testing.assert_array_equal(raw['train'], days[train])
    np.testing.assert_array_equal(raw['days'], np.repeat(days[test], 22))
    np.testing.assert_array_equal(raw['u'], np.tile(range(7, 92, 4), 9))
    np.testing.assert_allclose(raw['truth'], prev['truth'][:, 1:], atol=1e-8, rtol=0)
    np.testing.assert_allclose(raw['ridge'], prev['centered'][:, 1:], atol=1e-7, rtol=0)
    for j, d in enumerate(test):
        errors = {k: [] for k in ('medoid', 'mean', 'recent', 'ridge', 'hold')}
        for k, u in enumerate(range(7, 92, 4)):
            i = 22*j+k
            q, target = example(d, u)
            np.testing.assert_allclose(target, raw['truth'][i], atol=1e-8, rtol=0)
            indices = [85*t+u-7 for t in range(len(train))]
            near = sorted(indices, key=lambda n: (sum(((x[n]-q)/sd)**2), n))[:5]
            recent = list(reversed(indices))[:5]
            for group, ids in [('near', near), ('recent', recent)]:
                labels = days[[train[n//85] for n in ids]]
                np.testing.assert_array_equal(raw[group+'_dates'][i], labels)
                assert raw[group+'_choice'][i] == choose(y[ids])
            preds = {'medoid': y[near[choose(y[near])]], 'recent': y[recent[choose(y[recent])]],
                     'mean': y[near].mean(0), 'ridge': ((q-mu)/sd-offset)@beta+y.mean(0),
                     'hold': np.zeros(5)}
            for name, pred in preds.items():
                np.testing.assert_allclose(raw[name][i], pred, atol=1e-7, rtol=0)
                np.testing.assert_allclose(sum(pred), 0., atol=1e-7)
                errors[name].append(abs(pred-target))
        for name, values in errors.items():
            mae = np.mean(values, axis=0)
            daily.append((days[d], f, name, mae.mean(), mae[-1]))
            zones.append((days[d], f, name, *mae))
keys = ['day', 'fold', 'model']
metrics = ['allocation', 'zone5']
table = pd.DataFrame(daily, columns=keys+metrics)
for file, frame in [('daily.csv', table), ('zones.csv', pd.DataFrame(zones, columns=keys+['z1','z2','z3','z4','z5']))]:
    pd.testing.assert_frame_equal(frame.set_index(keys).sort_index(), pd.read_csv(out/file).set_index(keys).sort_index(), rtol=0, atol=1e-7)
    print(file, frame.groupby('model').mean(numeric_only=True))
starts = np.random.default_rng(0).integers(9, size=(3000,3,3))
idx = np.concatenate([9*f+(starts[:, f, j, None]+np.arange(3))%9 for f in range(3) for j in range(3)],axis=1)
intervals = pd.read_csv(out/'intervals.csv').set_index(['metric','reference'])
assert len(intervals) == 8
for metric in metrics:
    scores = table.pivot(index='day', columns='model', values=metric)
    for ref in ('mean','recent','ridge','hold'):
        v = (scores.medoid-scores[ref]).values
        np.testing.assert_allclose(intervals.loc[metric,ref], [v.mean(), *np.percentile(v[idx].mean(1),[2.5,97.5])],rtol=0,atol=1e-7)
        print(metric, ref, 'fold means', v.reshape(3,9).mean(1), 'negative days', sum(v < 0))
