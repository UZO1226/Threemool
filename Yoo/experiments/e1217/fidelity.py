"""Assess date-forward fidelity of shallow trees to paired checkpoint proposals."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

HERE = Path(__file__).resolve().parent
ROOT = Path('/home/jio/fcsrl_src/results')
OUT = Path(os.environ.get('E1217_OUT', ROOT / 'e1217'))
TABLES = Path(os.environ.get('E1217_TABLES', HERE))
METHODS = ('zero', 'constant', 'nh4', 'all')
TARGETS = ('full_frozen', 'full_prior', 'frozen_prior')
PAIRS = ((0, 1), (0, 2), (1, 2))
SPLIT = 16


def measurements():
    with np.load(ROOT / 'e1212/v11_observations.npz') as source:
        days = source['days']
        real = source['real'].reshape(33, 5, 95, 13)
        np.testing.assert_equal(real, np.broadcast_to(real[:, :1], real.shape))
        values = real[:, 0, 1:93].copy()
    assert days.tolist() == sorted(set(days)) and np.isfinite(values).all()
    return days, values


def fit_rules(inputs, target):
    fit_x = inputs[:SPLIT].reshape(-1, 13)
    fit_y = target[:SPLIT].ravel()
    test_x = inputs[SPLIT:].reshape(-1, 13)
    shape = target[SPLIT:].shape
    predictions = [np.zeros(shape), np.full(shape, np.median(fit_y))]
    models = {}
    for name, n_features in [('nh4', 1), ('all', 13)]:
        model = DecisionTreeRegressor(criterion='absolute_error', max_depth=2,
                                      min_samples_leaf=24, random_state=0)
        model.fit(fit_x[:, :n_features], fit_y)
        predictions.append(model.predict(test_x[:, :n_features]).reshape(shape))
        tree = model.tree_
        models[name] = dict(left=tree.children_left.tolist(), right=tree.children_right.tolist(),
                            feature=tree.feature.tolist(), threshold=tree.threshold.tolist(),
                            value=tree.value.ravel().tolist(), count=tree.n_node_samples.tolist())
    return np.stack(predictions), models


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    days, x = measurements()
    metrics, gates = [], []
    for seed in range(8):
        with np.load(ROOT / f'e1216/seed_{seed}.npz') as source:
            np.testing.assert_equal(source['days'], days)
            np.testing.assert_equal(source['starts'], np.arange(1, 90, 4))
            np.testing.assert_equal(source['nh4'].astype(x.dtype), x[:, ::4, 0])
            np.testing.assert_equal(source['arms'], ['full', 'frozen', 'prior', 'previous'])
            proposals = source['proposals'].reshape(4, 33, 92)
        all_predictions, models = [], {}
        for target_name, (left, right) in zip(TARGETS, PAIRS):
            target = proposals[left] - proposals[right]
            predictions, models[target_name] = fit_rules(x, target)
            all_predictions.append(predictions)
            error = abs(predictions - target[SPLIT:])
            mae = error.mean(axis=2).mean(axis=1)
            halves = mae[1] > 0 and mae[2] <= 0.5 * mae[1]
            comparable = mae[2] <= 1.10 * mae[3]
            gates.append([seed, target_name, halves, comparable, halves and comparable])
            high = x[SPLIT:, :, 0] > 4
            for label, mask in [('overall', np.ones_like(high)), ('normal', ~high), ('above', high)]:
                for method, errors in zip(METHODS, error):
                    subset = errors[mask]
                    metrics.append([seed, target_name, label, method, mask.any(1).sum(),
                                    subset.size, subset.mean() if subset.size else np.nan,
                                    (subset <= 450).mean() if subset.size else np.nan])
        np.savez_compressed(OUT / f'seed_{seed}.npz', days=days[SPLIT:], times=np.arange(1,93),
                            predictions=all_predictions, targets=TARGETS, methods=METHODS)
        (OUT / f'trees_{seed}.json').write_text(json.dumps(models, allow_nan=False))
    pd.DataFrame(metrics, columns='seed target stratum method days steps mae near'.split()).to_csv(TABLES/'metrics.csv', index=False)
    frame = pd.DataFrame(gates, columns='seed target halves comparable passed'.split())
    frame.to_csv(TABLES/'gates.csv', index=False)
    print(frame.groupby('target')[['halves','comparable','passed']].sum())


if __name__ == '__main__':
    main()
