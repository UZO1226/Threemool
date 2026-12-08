"""Forecast recorded operation with two dose constraints and shared nitrogen models."""
import argparse
import os
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'e35'))
from mapping import legacy_constraints, monotone_constraints
from surrogate_dw import features

ROOT = Path('/home/jio/fcsrl_src/results')
OUT = Path(os.environ.get('E1322_OUT', ROOT / 'e1322'))
ARMS = ('legacy', 'mapped', 'measured_do', 'persistence')
TARGETS = ('nh4', 'max_do')


def fit_models(state, exo, zone):
    flat = lambda a: a.reshape(-1, a.shape[-1])
    prior = np.concatenate([zone[:, :1], zone[:, :-2]], axis=1)
    x = features(flat(state[:, :-1]), flat(exo[:, :-1]), flat(zone[:, :-1]), flat(prior))
    delta = flat(np.diff(state, axis=1))
    banks = []
    for constraint in (legacy_constraints, monotone_constraints):
        bank = list(banks[0][:2]) if banks else []
        for j in range(len(bank), 5):
            model = HistGradientBoostingRegressor(
                max_iter=100, learning_rate=.08, max_leaf_nodes=15, min_samples_leaf=20,
                random_state=0, early_stopping=False, monotonic_cst=constraint(j))
            bank.append(model.fit(x, delta[:, j]))
        banks.append(bank)
    return banks, np.maximum(1., 1.2 * state.max(axis=(0, 1)))


def rollout(bank, hi, state, exo, zone, measured=False):
    d, t = np.indices((len(state), 92)).reshape(2, -1)
    water = state[d, t].copy()
    predicted = []
    for h in range(4):
        k = t + h
        if measured and h:
            water[:, 2:] = state[d, k, 2:]
        x = features(water, exo[d, k], zone[d, k], zone[d, np.maximum(0, k - 1)])
        change = np.column_stack([model.predict(x) for model in bank])
        water = np.clip(water + change, 0, hi)
        predicted.append(water.copy())
    return np.stack(predicted, axis=1).reshape(len(state), 92, 4, 5)


def endpoints(state):
    return np.stack([state[..., 0], state[..., 2:].max(axis=-1)], axis=-1)


def summarize(pred, observed, dates):
    actual = endpoints(observed)
    estimates = endpoints(pred)
    loss = np.abs(estimates - actual).mean(axis=2)
    daily = []
    alarms = []
    for j, arm in enumerate(ARMS):
        for h in (0, 3):
            for day, values in zip(dates, loss[j, :, h]):
                daily.append((day, arm, h + 1, *values))
        for target, name in enumerate(TARGETS):
            if arm == 'measured_do' and target == 1:
                continue
            truth = actual[:, :, 3, target] > (4, 2)[target]
            exceed = estimates[j, :, :, 3, target] > (4, 2)[target]
            alarms.append((arm, name, truth.size, truth.sum(), (exceed & truth).sum(),
                           (exceed & ~truth).sum()))
    pd.DataFrame(daily, columns=['date','arm','step',*TARGETS]).to_csv(OUT/'daily.csv', index=False)
    pd.DataFrame(alarms, columns=['arm','target','n','positive','tp','fp']).to_csv(OUT/'alarms.csv', index=False)
    rng = np.random.default_rng(0)
    starts = rng.integers(0, 9, size=(3000, 3, 3))
    resamples = (9 * np.arange(3)[None, :, None, None] +
                 (starts[..., None] + np.arange(3)) % 9).reshape(3000, 27)
    rows = []
    for a, b in [(1, 0), (1, 3), (2, 0), (2, 1)]:
        for target in range(1 if a == 2 else 2):
            left, right = loss[[a,b], :, 3, target]
            diff = left - right
            lo, up = np.quantile(diff[resamples].mean(axis=1), [.025, .975])
            rows.append((ARMS[a], ARMS[b], TARGETS[target], left.mean(), right.mean(),
                         diff.mean(), lo, up, (diff < 0).sum()))
    frame = pd.DataFrame(rows, columns='arm baseline target mae baseline_mae diff lo hi days_better'.split())
    frame.to_csv(OUT/'contrasts.csv', index=False)
    print(frame.to_string(index=False))


def run():
    with np.load(ROOT/'e1287/inputs.npz') as z:
        order = np.argsort(z['days'])
        days, state, exo, zone = (z[k][order] for k in ('days','state','exo','zone'))
    assert len(np.unique(days)) == len(days) == 45
    OUT.mkdir(parents=True, exist_ok=True)
    if any(OUT.iterdir()):
        raise FileExistsError(OUT)
    packs, observations, eval_days = [], [], []
    for fold, (train, test) in enumerate(TimeSeriesSplit(n_splits=3,test_size=9,gap=2).split(days)):
        train = train[train > 0]
        assert len(train) == 15 + 9*fold and train.max() + 3 == test.min()
        banks, hi = fit_models(state[train], exo[train], zone[train])
        args = hi, state[test], exo[test], zone[test]
        legacy, mapped = (rollout(bank, *args) for bank in banks)
        oracle = rollout(banks[0], *args, measured=True)
        other = rollout(banks[1], *args, measured=True)
        np.testing.assert_array_equal(oracle[..., :2], other[..., :2])
        np.testing.assert_array_equal(legacy[:, :, 0, :2], mapped[:, :, 0, :2])
        persistence = np.repeat(state[test, :92, None, :], 4, axis=2)
        observed = np.stack([state[test, h:h+92] for h in range(1, 5)], axis=2)
        pred = np.stack([legacy, mapped, oracle, persistence])
        assert np.isfinite(pred).all() and np.isfinite(observed).all()
        joblib.dump((banks,hi), OUT/f'models{fold}.joblib')
        np.savez_compressed(OUT/f'fold{fold}.npz', pred=pred, observed=observed, arms=ARMS,
                            train=days[train], test=days[test])
        packs.append(pred)
        observations.append(observed)
        eval_days.extend(days[test])
    summarize(np.concatenate(packs,axis=1), np.concatenate(observations), eval_days)


def smoke():
    class Increment:
        def __init__(self, column):
            self.column = column

        def predict(self, x):
            return x[:, self.column]

    state = np.ones((1,96,5))
    state[0,:,2] = np.arange(96)
    state[0,:,3] = 1 + np.arange(96)
    exo = np.zeros((1,96,9))
    zone = np.full((1,96,5), 1000.)
    bank = [Increment(j) for j in (2, 0, 14, 19, 6)]
    args = np.full(5,1e6), state, exo, zone
    own = rollout(bank, *args)
    injected = rollout(bank, *args, measured=True)
    np.testing.assert_array_equal(own, injected)
    zone *= 2
    own = rollout(bank, *args)
    injected = rollout(bank, *args, measured=True)
    np.testing.assert_array_equal(own[:,:,0], injected[:,:,0])
    np.testing.assert_array_equal(own[:,:,3,0]-injected[:,:,3,0], 6)
    assert own.shape == (1,92,4,5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    smoke() if parser.parse_args().smoke else run()
