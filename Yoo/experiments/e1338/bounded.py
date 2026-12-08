"""Replay original and range-constrained mixes while preserving their path totals."""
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
OUT = Path(os.getenv('E1338_OUT', ROOT/'e1338'))
ARMS = ('total', 'share', 'bounded_total', 'bounded_share')
MODELS = ('tree','anchored')


def project(x, low, high):
    sums = x.sum(-1, keepdims=True)
    if np.any((sums < low.sum()) | (sums > high.sum())):
        raise ValueError('Infeasible flow total')
    left = (low-x).min(-1, keepdims=True)
    right = (high-x).max(-1, keepdims=True)
    for _ in range(64):
        mid = (left+right)/2
        below = np.clip(x+mid,low,high).sum(-1,keepdims=True) < sums
        left, right = np.where(below,mid,left), np.where(below,right,mid)
    changed = ((x<low)|(x>high)).any(-1,keepdims=True)
    return np.where(changed,np.clip(x+(left+right)/2,low,high),x)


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
    x = np.array([[9.,-1,1,4,2],[1.,2,3,4,5]])
    limits = np.full(5,5.)
    # Nine is capped at five. The four remaining coordinates share the excess.
    np.testing.assert_allclose(project(x,np.zeros(5),limits),[[5,0,2,5,3],[1,2,3,4,5]])
    try:
        project(x+20, np.zeros(5),limits)
    except ValueError:
        return
    raise AssertionError('infeasible input accepted')


def run():
    OUT.mkdir(exist_ok=True)
    if any(OUT.iterdir()):
        raise FileExistsError(OUT)
    with np.load(ROOT/'e1287/inputs.npz') as src:
        order = src['days'].argsort()
        dates, flow, state, exo = [src[k][order] for k in ('days','zone','state','exo')]
    rows, moves = [], []
    for fold in range(3):
        start = 18+9*fold
        train = flow[1:start-2]
        low,high = train.min((0,1)),train.max((0,1))
        with np.load(ROOT/f'e1337/fold{fold}.npz') as old:
            orig = old['air'][1:3]
            sums = orig.sum(-1)
            keep = ((sums>=low.sum())&(sums<=high.sum())).all((0,2))
            air = orig[:,keep]
            air = np.concatenate([air,project(air,low,high)])
            u = old['u'][keep]
            d = np.repeat(np.arange(start,start+9),21)[keep]
            np.testing.assert_array_equal(dates[d],np.repeat(old['dates'],21)[keep])
            reference = old['paths'][0,0,keep]
            expected = old['paths'][1:3][:,:,keep]
        banks,upper = joblib.load(ROOT/f'e1322/models{fold}.joblib')
        initial = state[d,u+1]
        env = exo[d[:,None],u[:,None]+np.arange(1,5)]
        paths = []
        for commands in air:
            args = banks[1],upper,initial,env,commands,flow[d,u]
            tree = rollout(*args)
            oxygen = np.maximum(0,initial[:,4:5]+(tree[...,4]-reference[...,4]))
            paths.append(np.stack([tree,rollout(*args,oxygen)]))
        paths = np.stack(paths)
        np.testing.assert_array_equal(paths[:2],expected)
        np.testing.assert_allclose(air[:2].sum(-1),air[2:].sum(-1),rtol=0,atol=1e-8)
        np.savez_compressed(OUT/f'fold{fold}.npz',dates=dates[d],u=u,keep=keep,low=low,high=high,
                            air=air,paths=paths,arms=ARMS,models=MODELS)
        score = minutes(paths)
        for day in dates[start:start+9]:
            mask = dates[d]==day
            for j,label in enumerate(ARMS[:2]):
                delta = abs(air[j,mask]-air[2+j,mask])
                moves.append((fold,day,label,mask.sum(),(delta>1e-9).any((1,2)).sum(),
                              delta.sum()/8/mask.sum() if mask.any() else np.nan))
            for m,model in enumerate(MODELS):
                for e,metric in enumerate(('nh4','do')):
                    values = score[:,m,mask,e].mean(1) if mask.any() else np.full(4,np.nan)
                    rows.append((fold,day,model,metric,*values))
    pd.DataFrame(moves,columns='fold date mix eligible modified mean_moved_nm3'.split()).to_csv(OUT/'moves.csv',index=False)
    daily = pd.DataFrame(rows,columns=['fold','date','model','metric',*ARMS])
    daily.to_csv(OUT/'daily.csv',index=False)
    starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
    indices = (9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    summaries = []
    for (model,metric), frame in daily.groupby(['model','metric']):
        frame = frame.sort_values(['fold','date'])
        original = frame.share-frame.total
        bounded = frame.bounded_share-frame.bounded_total
        differences = dict(original=original,bounded=bounded,change=bounded-original,
                           total_change=frame.bounded_total-frame.total,share_change=frame.bounded_share-frame.share)
        for term,series in differences.items():
            v = series.to_numpy()
            ci = np.quantile(v[indices].mean(1),[.025,.975])
            summaries.append((model,metric,term,v.mean(),*ci))
    report = pd.DataFrame(summaries,columns='model metric term mean lo hi'.split())
    report.to_csv(OUT/'intervals.csv',index=False)
    print(report.to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    smoke() if parser.parse_args().smoke else run()
