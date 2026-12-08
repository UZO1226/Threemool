"""Rebuild individual examples and fit centered normal equations independently."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.getenv('E1332_OUT', root/'e1332'))
z = np.load(root/'e1287/inputs.npz')
order = np.argsort(z['days'])
days = z['days'][order]
data = [(z['zone'][i], z['exo'][i], z['state'][i]) for i in order]


def reconstruct(indices, step):
    inputs, targets = [], []
    for i in indices:
        zone, exo, state = data[i]
        for t in range(3, 88, step):
            row = [value for quarter in zone[t:t+4] for value in quarter]
            row.extend(exo[t+3])
            for at in (t+4, t):
                for col in (0, 2, 3, 4):
                    row.extend((state[at, col], state[at, col]-state[at-1, col]))
            row.append(sum(zone[t+4])-sum(zone[t+3]))
            inputs.append(row)
            flow = [sum(zone[t+j]) for j in range(5, 9)]
            average = sum(flow)/4
            targets.append([average-sum(zone[t+3]), flow[0]-average])
    return np.array(inputs), np.array(targets)


rows = []
for fold in range(3):
    start = 18+9*fold
    train = list(range(1, start-2))
    test = list(range(start, start+9))
    raw = np.load(out/f'fold{fold}.npz')
    np.testing.assert_array_equal(raw['train'], days[train])
    np.testing.assert_array_equal(raw['days'], np.repeat(days[test], 22))
    np.testing.assert_array_equal(raw['u'], np.tile(np.arange(7, 92, 4), 9))
    x, y = reconstruct(train, 1)
    xt, yt = reconstruct(test, 4)
    np.testing.assert_allclose(raw['truth'], yt, atol=1e-9, rtol=0)
    previous = np.load(root/f'e1331/fold{fold}.npz')
    for key in ('base', 'fresh', 'days', 'train', 'truth', 'u'):
        np.testing.assert_array_equal(raw[key], previous[key])
    extra = {'base': [], 'fresh': range(29, 37), 'known': [45],
             'known_fresh': [45, *range(29, 37)], 'known_stale': [45, *range(37, 45)]}
    predictions = {'hold_current': np.column_stack((xt[:, 45], np.zeros(len(yt))))}
    for model, added in extra.items():
        cols = list(range(29))+list(added)
        design = x[:, cols]
        sd = design.std(0)
        sd[np.ptp(design, axis=0) == 0] = 1
        a = (design-design.mean(0))/sd
        offset = a.mean(0)
        a -= offset
        coef = np.linalg.solve(a.T@a+np.eye(len(cols)), a.T@(y-y.mean(0)))
        predictions[model] = ((xt[:, cols]-design.mean(0))/sd-offset)@coef+y.mean(0)
    for model, pred in predictions.items():
        np.testing.assert_allclose(raw[model], pred, atol=1e-7, rtol=0)
        mae = abs(pred-yt).reshape(9, 22, 2).mean(1)
        rows.extend((day, fold, model, *value) for day, value in zip(days[test], mae))
cols = ['day', 'fold', 'model', 'hour_mean', 'first_deviation']
table = pd.DataFrame(rows, columns=cols).set_index(cols[:3]).sort_index()
actual = pd.read_csv(out/'daily.csv').set_index(cols[:3]).sort_index()
pd.testing.assert_frame_equal(table, actual, atol=1e-7, rtol=0)
starts = np.random.default_rng(0).integers(9, size=(3000, 3, 3))
indices = np.concatenate([9*f+(starts[:, f, j, None]+np.arange(3))%9
                          for f in range(3) for j in range(3)], axis=1)
intervals = pd.read_csv(out/'intervals.csv').set_index(['metric', 'contrast'])
weights = {
    'fresh_given_current': {'known_fresh': 1, 'known': -1},
    'fresh_vs_stale_given_current': {'known_fresh': 1, 'known_stale': -1},
    'fresh_vs_hold_current': {'known_fresh': 1, 'hold_current': -1},
    'fresh_without_current': {'fresh': 1, 'base': -1},
    'change_in_fresh_contrast': {'known_fresh': 1, 'known': -1, 'fresh': -1, 'base': 1},
}
assert len(intervals) == 10
for metric in cols[3:]:
    for name, terms in weights.items():
        delta = sum(w*table.xs(model, level='model')[metric].values for model, w in terms.items())
        estimates = [delta.mean(), *np.percentile(delta[indices].mean(1), [2.5, 97.5])]
        np.testing.assert_allclose(intervals.loc[metric, name], estimates, atol=1e-7, rtol=0)
        print(metric, name, 'fold means', delta.reshape(3, 9).mean(1), 'negative days', sum(delta < 0))
print('Verified previous forecasts, 594 origins, six current forecasts, daily errors and ten intervals.')
