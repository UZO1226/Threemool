"""Attribute the last DO3 transition to four groups of paired inputs."""
import argparse
from itertools import permutations
from math import comb
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path('/home/jio/fcsrl_src/results')
GROUPS = ('nitrogen', 'other_do', 'prior_do3', 'air')
MODES = ('local', 'cyclic')


def contributions(values):
    result = np.zeros((*values.shape[:-1], 4))
    for order in permutations(range(4)):
        mask = 0
        for group in order:
            enlarged = mask | (1 << group)
            result[..., group] += (values[..., enlarged] - values[..., mask]) / 24
            mask = enlarged
    for group in range(4):
        bit = 1 << group
        margins = [(values[..., m | bit] - values[..., m]) / (4 * comb(3, m.bit_count()))
                   for m in range(16) if not m & bit]
        np.testing.assert_allclose(result[..., group], sum(margins), atol=1e-12, rtol=0)
    np.testing.assert_allclose(result.sum(-1), values[..., 15] - values[..., 0], atol=1e-12, rtol=0)
    return result


def smoke():
    values = np.array([2*(m & 1) + 6*bool((m & 3) == 3) - 5*bool(m & 8) for m in range(16)])
    np.testing.assert_allclose(contributions(values), [5, 3, 0, -5], atol=1e-12)


def evaluate(model, bound, states, flows, exogenous):
    values = []
    for mask in range(16):
        n, other, own, air = [(mask >> j) & 1 for j in range(4)]
        x = np.column_stack((states[n, :, :2], states[other, :, 2:4], states[own, :, 4],
                             exogenous, flows[air]))
        values.append(np.clip(x[:, 4] + model.predict(x), 0, bound))
    return np.stack(values, axis=-1)


def run(out):
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    raw = np.load(ROOT/'e1287/inputs.npz')
    order = raw['days'].argsort()
    dates, exo = raw['days'][order], raw['exo'][order]
    daily = []
    for fold in range(3):
        archive = np.load(ROOT/f'e1326/fold{fold}.npz')
        inputs = np.load(ROOT/f'e1325/fold{fold}.npz')
        selected = np.arange(18+fold*9, 27+fold*9)
        np.testing.assert_array_equal(archive['test'], dates[selected])
        np.testing.assert_array_equal(inputs['dates'], dates[selected])
        rows, origins = np.indices((9, 89)).reshape(2, -1)
        env = exo[selected[rows], origins+6]
        _, bounds = joblib.load(ROOT/f'e1322/models{fold}.joblib')
        fits = joblib.load(ROOT/f'e1326/models{fold}.joblib')
        for index, (mode, zone) in enumerate(zip(MODES, (4, 2)), 1):
            paths = archive['paths'][index, :2].reshape(2, -1, 4, 5)
            states = paths[:, :, 2]
            air = inputs['air'][:2].reshape(2, -1, 4, 5)
            flows = air[:, :, [3, 2], zone] / 1000
            assert (flows[1] <= flows[0] + 1e-12).all()
            values = evaluate(fits[mode][2], bounds[4], states, flows, env)
            np.testing.assert_array_equal(values[:, [0, 15]].T, paths[:, :, 3, 4])
            phi = contributions(values)
            assert np.max(phi[:, 3]) < 1e-12
            carry = states[1, :, 4] - states[0, :, 4]
            change = values[:, 15] - values[:, 0]
            np.savez_compressed(out/f'{mode}{fold}.npz', values=values, contributions=phi,
                                carry=carry, dates=dates[selected])
            for day, date in enumerate(dates[selected]):
                on_day = rows == day
                for name, mask in [('all', np.ones_like(on_day)), ('up', change > 0),
                                   ('down', change < 0), ('same', change == 0)]:
                    take = on_day & mask
                    data = np.column_stack((phi, carry, phi[:, 2]-carry, change))
                    daily.append((mode, fold, date, name, take.sum(), *(data[take].sum(0)/89)))
    table = pd.DataFrame(daily, columns=['mode','fold','date','direction','count',*GROUPS,
                                         'carry','prior_do3_minus_carry','change'])
    table.to_csv(out/'daily.csv', index=False)
    starts = np.random.default_rng(0).integers(9, size=(3000, 3, 3))
    dates_idx = (9*np.arange(3)[None,:,None,None] + (starts[...,None]+np.arange(3))%9).reshape(-1,27)
    intervals = []
    for mode in MODES:
        up = table[(table.direction=='up') & (table['mode']==mode)].sort_values('date')
        for comparison in ('nitrogen','other_do'):
            diff = (up.prior_do3-up[comparison]).to_numpy()
            intervals.append((mode, comparison, diff.mean(), *np.quantile(diff[dates_idx].mean(1), [.025,.975])))
    estimates = pd.DataFrame(intervals, columns=['mode','comparison','mean','lo','hi'])
    estimates.to_csv(out/'intervals.csv', index=False)
    print(estimates.to_string(index=False))
    print(table.groupby(['mode','direction'])[[*GROUPS,'carry','change']].mean().to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    if parser.parse_args().smoke:
        smoke()
    else:
        run(Path(os.environ.get('E1327_OUT', ROOT/'e1327')))
