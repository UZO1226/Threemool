"""One-hour, matched-volume replay of a historical allocation direction."""
import argparse
import os
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'e30'))
from surrogate_dw import features

ROOT = Path('/home/jio/fcsrl_src/results')
OUT = Path(os.getenv('E1336_OUT', ROOT / 'e1336'))
ARMS = ('hold', 'forward', 'reverse', 'logged')
MODELS = ('tree', 'anchored')
ENDPOINTS = ('nh4_minutes', 'do_minutes')


def allocate(base, forecast):
    direction = forecast - forecast.mean(axis=1, keepdims=True)
    bounds = np.full_like(base, np.inf)
    np.divide(base, abs(direction), where=direction != 0, out=bounds)
    scale = np.minimum(1., bounds.min(axis=1))
    change = direction * scale[:, None]
    return scale, np.stack((base, base + change, base - change))


def rollout(models, upper, state, env, air, previous, oxygen=None):
    steps = []
    for h in range(4):
        x = features(state, env[:, h], air[:, h], previous)
        delta = np.column_stack([model.predict(x) for model in models])
        state = np.clip(state + delta, 0., upper)
        if oxygen is not None:
            state[:, 4] = oxygen[:, h]
        steps.append(state)
        previous = air[:, h]
    return np.stack(steps, axis=1)


def minutes(states):
    return np.stack(((states[..., 0] > 4).sum(-1),
                     (states[..., 2:].max(-1) > 2).sum(-1)), axis=-1) * 15


def smoke():
    base = np.array([[1., 4, 0, 0, 0], [0., 3, 0, 0, 0], [1., 1, 1, 1, 1]])
    values = np.array([[2., -2, 0, 0, 0], [1., -1, 0, 0, 0], [1., 1, 1, 1, 1]])
    scale, arms = allocate(base, values)
    np.testing.assert_array_equal(scale, [.5, 0, 1])
    np.testing.assert_array_equal(arms[1, 0], [2, 3, 0, 0, 0])
    np.testing.assert_array_equal(arms[2, 0], [0, 5, 0, 0, 0])
    sample = np.zeros((1, 4, 5))
    sample[0, :, 0] = [4, 5, 4, 6]
    sample[0, 1, 4] = 2.1
    np.testing.assert_array_equal(minutes(sample), [[30, 15]])


def run():
    OUT.mkdir(exist_ok=True)
    if any(OUT.iterdir()):
        raise FileExistsError(OUT)
    with np.load(ROOT / 'e1287/inputs.npz') as source:
        dates, state, exo, flow = [source[k] for k in ('days', 'state', 'exo', 'zone')]
    rows = []
    for fold in range(3):
        banks, upper = joblib.load(ROOT / f'e1322/models{fold}.joblib')
        with np.load(ROOT / f'e1335/fold{fold}.npz') as forecasts:
            keep = forecasts['u'] <= 87
            days, u, mean = [forecasts[k][keep] for k in ('days', 'u', 'mean')]
        d = np.array([np.flatnonzero(dates == day).item() for day in days])
        times = u[:, None] + np.arange(1, 5)
        index = d[:, None], times
        base = flow[d, u]
        initial = state[d, u + 1]
        assert (base >= 0).all()
        scale, commands = allocate(base, mean)
        air = np.concatenate((np.repeat(commands[:, :, None, :], 4, axis=2), flow[index][None]))
        assert air.min() >= -1e-10
        np.testing.assert_allclose(air[:3].sum(-1) - base.sum(-1)[None, :, None], 0, atol=1e-9)
        paths = []
        for arm in air:
            args = banks[1], upper, initial, exo[index], arm, base
            tree = rollout(*args)
            if not paths:
                reference = tree
            oxygen = np.maximum(0., initial[:, 4:5] + (tree[..., 4] - reference[..., 4]))
            paths.append(np.stack((tree, rollout(*args, oxygen))))
        paths = np.stack(paths)
        observed = state[d[:, None], times + 1]
        np.savez_compressed(OUT / f'fold{fold}.npz', days=days, u=u, scale=scale, air=air,
                            paths=paths, observed=observed, arms=ARMS, models=MODELS)
        for day in np.unique(days):
            mask = days == day
            for i, arm in enumerate(ARMS):
                dose = .25 * air[i, mask].sum(axis=(1, 2))
                moved = .125 * abs(air[i, mask] - air[0, mask]).sum(axis=(1, 2))
                for j, model in enumerate(MODELS):
                    endpoints = minutes(paths[i, j, mask])
                    error = abs(endpoints - minutes(observed[mask])).mean(0) if arm == 'logged' else [np.nan]*2
                    rows.append([fold, day, arm, model, *endpoints.mean(0), dose.mean(), moved.mean(), *error])
    daily = pd.DataFrame(rows, columns=['fold','day','arm','model',*ENDPOINTS,'air_nm3','half_l1_nm3',
                                       'logged_nh4_mae','logged_do_mae'])
    daily.to_csv(OUT / 'daily.csv', index=False)
    starts = np.random.default_rng(0).integers(9, size=(3000, 3, 3))
    draws = (9*np.arange(3)[None,:,None,None] + (starts[...,None]+np.arange(3))%9).reshape(-1,27)
    result = []
    for model in MODELS:
        for metric in ENDPOINTS:
            frame = daily[daily.model == model].pivot(index=['fold','day'], columns='arm', values=metric)
            for other in ('hold', 'reverse'):
                diff = (frame.forward - frame[other]).to_numpy()
                ci = np.quantile(diff[draws].mean(1), [.025,.975])
                result.append([model, metric, other, diff.mean(), *ci, (diff < 0).sum(), (diff > 0).sum()])
    table = pd.DataFrame(result, columns='model metric baseline difference lo hi lower_days higher_days'.split())
    table.to_csv(OUT / 'intervals.csv', index=False)
    print(table.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    smoke() if parser.parse_args().smoke else run()
