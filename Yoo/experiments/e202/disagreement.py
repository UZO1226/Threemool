"""One-step ensemble forecasts from identical recorded inputs on development days."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'e144'))
import choices

root = choices.ROOT


def predictions(dyn, days, dates):
    states, exo, zone, prev = [], [], [], []
    for day in dates:
        record = days[day]
        z = record['zone'][:-1]
        states.append(record['state'][:-1])
        exo.append(record['exo'][:-1])
        zone.append(z)
        prev.append(np.vstack((z[:1], z[:-1])))
    inputs = list(map(np.concatenate, (states, exo, zone, prev)))
    assert len(inputs[0]) == 40 * 95
    return np.stack([dyn.step(*inputs, np.full(len(inputs[0]), m)) for m in range(5)]).mean(axis=0)


def compare(out):
    rows = []
    for prefix in (108, 148):
        _, prep = choices.folds.paths(root/'e139/main', prefix)
        splits, days = choices.folds.load_days(prep/'data.pkl')
        paths = dict(raw=prep/'surrogate.pkl', refit=root/f'e198/prefix{prefix}/surrogate.pkl',
                     v11=root/'e50/prepared/surrogate.pkl',
                     past148=root/'e139/main/prefix148/prepared/surrogate.pkl')
        preds = {label: predictions(choices.trial.fast.FastDynamics(path), days, splits['val'])
                 for label, path in paths.items()}
        if prefix == 148:
            np.testing.assert_array_equal(preds['raw'], preds['past148'])
        for a, b in [('raw','refit'), ('v11','past148')]:
            first, second = preds[a], preds[b]
            difference = np.abs(first - second)
            x = np.column_stack((difference[:, 0], difference[:, 2:5],
                                 abs(first[:, 2:5].max(1) - second[:, 2:5].max(1))))
            for day, values in zip(splits['val'], x.reshape(40, 95, 5)):
                rows.append(dict(prefix=prefix, day=day, pair=f'{a}/{b}',
                                 **dict(zip(('nh','do1','do2','do3','max_do'), values.mean(0)))))
    pd.DataFrame(rows).to_csv(out/'disagreement_daily.csv', index=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    compare(p.parse_args().out)
