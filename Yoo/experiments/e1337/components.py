"""Attribute the modeled recorded-versus-held difference to two entire flow paths."""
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
OUT = Path(os.getenv('E1337_OUT', ROOT / 'e1337'))
ARMS = ('hold', 'total_only', 'share_only', 'logged')
MODELS = ('tree', 'anchored')
METRICS = ('nh4', 'do')


def shares(flow):
    total = flow.sum(axis=-1, keepdims=True)
    return np.divide(flow, total, out=np.full_like(flow, .2), where=total > 0)


def crossed_flows(prior, logged):
    hold = np.broadcast_to(prior[:, None], logged.shape)
    total = logged.sum(-1, keepdims=True) * shares(hold)
    share = hold.sum(-1, keepdims=True) * shares(logged)
    return np.stack((hold, total, share, logged))


def contributions(scores):
    hold, total, share, logged = scores
    total_part = ((total - hold) + (logged - share)) / 2
    share_part = ((share - hold) + (logged - total)) / 2
    return dict(total=total_part, share=share_part, share_minus_total=share_part-total_part,
                interaction=logged-total-share+hold, total_alone=total-hold,
                share_alone=share-hold, logged_minus_hold=logged-hold)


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
    prior = np.array([[0., 0, 1, 3, 0], [0., 0, 0, 0, 0]])
    logged = np.array([[[0., 2, 2, 0, 4]], [[0., 0, 0, 0, 0]]])
    air = crossed_flows(prior, logged)
    np.testing.assert_array_equal(air[1, 0, 0], [0, 0, 2, 6, 0])
    np.testing.assert_array_equal(air[2, 0, 0], [0, 1, 1, 0, 2])
    np.testing.assert_allclose(shares(logged)[1], .2)
    c = contributions(np.array([0., 2, 3, 9]))
    assert (c['total'], c['share'], c['interaction']) == (4., 5., 4.)


def run():
    OUT.mkdir(exist_ok=True)
    if any(OUT.iterdir()):
        raise FileExistsError(OUT)
    with np.load(ROOT / 'e1287/inputs.npz') as src:
        sort = np.argsort(src['days'])
        days, state, exo, flow = [src[k][sort] for k in ('days','state','exo','zone')]
    assert np.all(flow >= 0)
    rows, volumes = [], []
    for fold in range(3):
        banks, upper = joblib.load(ROOT / f'e1322/models{fold}.joblib')
        start = 18+9*fold
        train = flow[1:start-2]
        dates = days[start:start+9]
        d = np.repeat(np.arange(start,start+9), 21)
        u = np.tile(np.arange(7,88,4), 9)
        k = u[:,None] + np.arange(1,5)
        prior = flow[d,u]
        logged = flow[d[:,None],k]
        initial = state[d,u+1]
        env = exo[d[:,None],k]
        air = crossed_flows(prior, logged)
        paths = []
        for commands in air:
            args = banks[1], upper, initial, env, commands, prior
            tree = rollout(*args)
            if not paths:
                reference = tree
            oxygen = np.maximum(0, initial[:,4:5] + (tree[...,4]-reference[...,4]))
            paths.append(np.stack([tree, rollout(*args, oxygen)]))
        paths = np.stack(paths)
        np.savez_compressed(OUT/f'fold{fold}.npz', dates=dates, u=u, air=air, paths=paths,
                            arms=ARMS, models=MODELS)
        scores = minutes(paths).reshape(4, 2, 9, 21, 2).mean(axis=3)
        parts = contributions(scores)
        for i, date in enumerate(dates):
            for m, model in enumerate(MODELS):
                for j, metric in enumerate(METRICS):
                    row = dict(date=date, fold=fold, model=model, metric=metric)
                    row.update(zip(ARMS,scores[:,m,i,j]))
                    row.update({name: value[m,i,j] for name,value in parts.items()})
                    rows.append(row)
        for name,command in zip(ARMS,air):
            outside = (command < train.min((0,1))) | (command > train.max((0,1)))
            volumes.append(dict(fold=fold,arm=name,mean_volume=command.sum((1,2)).mean()/4,
                                outside_windows=outside.any((1,2)).sum(),
                                zero_prior=(prior.sum(-1)==0).sum(),zero_logged=(logged.sum(-1)==0).sum()))
    daily = pd.DataFrame(rows)
    daily.to_csv(OUT/'daily.csv',index=False)
    pd.DataFrame(volumes).to_csv(OUT/'volumes.csv',index=False)
    starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
    draws = (9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    intervals = []
    for (model,metric), frame in daily.groupby(['model','metric']):
        for name in parts:
            values = frame.sort_values(['fold','date'])[name].to_numpy()
            lo,hi = np.quantile(values[draws].mean(1),[.025,.975])
            intervals.append((model,metric,name,values.mean(),lo,hi))
    table = pd.DataFrame(intervals,columns='model metric term mean lo hi'.split())
    table.to_csv(OUT/'intervals.csv',index=False)
    print(table.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    smoke() if parser.parse_args().smoke else run()
