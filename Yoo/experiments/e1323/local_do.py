"""Replace the third oxygen path inside the frozen mapped transition model."""
import argparse
import os
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'e30'))
from surrogate_dw import features

ROOT = Path('/home/jio/fcsrl_src/results')
OUT = Path(os.environ.get('E1323_OUT', ROOT/'e1323'))
ARMS = ('mapped', 'hold_do3', 'centered', 'level', 'persistence')
ORIGINS = np.arange(3, 92)


def history(sensor, level):
    past = sensor[:, ORIGINS[:, None] + np.arange(-3, 1)]
    anchor = past[..., -1:]
    relative = past[..., :-1] - anchor
    inputs = np.concatenate((relative, anchor), axis=-1) if level else relative
    return inputs.reshape(-1, inputs.shape[-1]), anchor.reshape(-1, 1)


def fit(sensor, level):
    x, anchor = history(sensor, level)
    future = sensor[:, ORIGINS[:, None] + np.arange(1, 5)]
    return Ridge(alpha=1., solver='svd').fit(x, future.reshape(-1, 4) - anchor)


def predict_do(model, sensor, level):
    x, anchor = history(sensor, level)
    return np.maximum(0, anchor + model.predict(x))


def rollout(bank, hi, state, exo, zone, oxygen=None):
    day = np.repeat(np.arange(len(state)), len(ORIGINS))
    origin = np.tile(ORIGINS, len(state))
    water = state[day, origin].copy()
    path = []
    for h in range(4):
        k = origin + h
        x = features(water, exo[day,k], zone[day,k], zone[day,k-1])
        delta = np.column_stack([tree.predict(x) for tree in bank])
        water = np.clip(water + delta, 0, hi)
        if oxygen is not None:
            water[:, 4] = oxygen[:, h]
        path.append(water)
    return np.stack(path, axis=1).reshape(len(state), len(ORIGINS), 4, 5)


def outcomes(z):
    return np.stack((z[...,0], z[...,2:].max(-1)), axis=-1)


def summarize(pred, truth, dates):
    pred, actual = outcomes(pred), outcomes(truth)
    loss = abs(pred - actual).mean(axis=2)
    daily, alarms, intervals = [], [], []
    for i, arm in enumerate(ARMS):
        for step in (0, 3):
            for d, date in enumerate(dates):
                daily.append((date, d//9, arm, step+1, *loss[i,d,step]))
        for j, limit in enumerate((4,2)):
            future = actual[:,:,3,j] > limit
            initial_safe = pred[-1,:,:,3,j] <= limit
            alarm = pred[i,:,:,3,j] > limit
            alarms.append((arm, ('nh4','max_do')[j], (initial_safe & future).sum(),
                           (initial_safe & future & alarm).sum(), (initial_safe & ~future & alarm).sum()))
    rng = np.random.default_rng(0)
    starts = rng.integers(0,9,size=(3000,3,3))
    idx = (9*np.arange(3)[None,:,None,None] + (starts[...,None]+np.arange(3))%9).reshape(3000,27)
    for other in (0,1,3,4):
        for j, target in enumerate(('nh4','max_do')):
            left, right = loss[[2, other],:,3,j]
            diff = left-right
            lo, hi = np.percentile(diff[idx].mean(1), [2.5,97.5])
            intervals.append((ARMS[other],target,left.mean(),right.mean(),diff.mean(),lo,hi,(diff<0).sum()))
    for rows, columns, stem in [(daily, 'date fold arm step nh4 max_do','daily'),
                                (alarms, 'arm target new_positive detected false_alarm','alarms'),
                                (intervals, 'baseline target centered_mae baseline_mae diff lo hi days_better','contrasts')]:
        frame = pd.DataFrame(rows,columns=columns.split())
        frame.to_csv(OUT/f'{stem}.csv',index=False)
    print(frame.to_string(index=False))


def run():
    OUT.mkdir(exist_ok=True)
    if any(OUT.iterdir()):
        raise FileExistsError(OUT)
    with np.load(ROOT/'e1287/inputs.npz') as data:
        idx = np.argsort(data['days'])
        dates, state, exo, zone = [data[k][idx] for k in ('days','state','exo','zone')]
    predictions, observations, evaluation, caps = [], [], [], []
    for fold in range(3):
        ref = np.load(ROOT/f'e1322/fold{fold}.npz')
        train, test = (np.flatnonzero(np.isin(dates,ref[k])) for k in ('train','test'))
        assert train.max()+3 == test.min() and len(train)==15+9*fold and len(test)==9
        banks, hi = joblib.load(ROOT/f'e1322/models{fold}.joblib')
        args = banks[1], hi, state[test], exo[test], zone[test]
        training, sensor = state[train,:,4], state[test,:,4]
        centered, level = (fit(training,flag) for flag in (False, True))
        anchor = history(sensor, False)[1]
        fixed = np.repeat(anchor,4,axis=1)
        relative = predict_do(centered,sensor,False)
        absolute = predict_do(level,sensor,True)
        pers = np.repeat(state[test][:,ORIGINS,None,:],4,axis=2)
        pred = np.stack([rollout(*args, oxygen) for oxygen in (None,fixed,relative,absolute)] + [pers])
        truth = state[test][:, ORIGINS[:,None]+np.arange(1,5)]
        np.testing.assert_array_equal(pred[0],ref['pred'][1,:,3:])
        np.testing.assert_array_equal(pers,ref['pred'][3,:,3:])
        np.testing.assert_array_equal(truth,ref['observed'][:,3:])
        np.testing.assert_array_equal(pred[:4,:,:,0,:4],np.broadcast_to(pred[0,:,:,0,:4],pred[:4,:,:,0,:4].shape))
        assert np.isfinite(pred).all() and np.isfinite(truth).all()
        caps.append((fold,hi[4],anchor.size,(anchor>hi[4]).sum(),relative.size,(relative>hi[4]).sum()))
        np.savez_compressed(OUT/f'fold{fold}.npz',arms=ARMS,dates=dates[test],train=dates[train],pred=pred,
                            truth=truth,centered_coef=centered.coef_,centered_intercept=centered.intercept_,
                            level_coef=level.coef_,level_intercept=level.intercept_)
        predictions.append(pred)
        observations.append(truth)
        evaluation.extend(dates[test])
    pd.DataFrame(caps,columns='fold ceiling origins origins_above forecasts forecasts_above'.split()).to_csv(OUT/'caps.csv',index=False)
    summarize(np.concatenate(predictions,axis=1),np.concatenate(observations),evaluation)


def smoke():
    rng = np.random.default_rng(2)
    data = rng.normal(8,.1,size=(5,96))
    model = fit(data,False)
    pred = predict_do(model,data,False)
    np.testing.assert_allclose(predict_do(model,data+3,False),pred+3,atol=1e-12)
    edited = data.copy()
    edited[:,50:] += 2
    np.testing.assert_array_equal(predict_do(model,edited,False).reshape(5,89,4)[:,:47],pred.reshape(5,89,4)[:,:47])
    x,a = history(data,True)
    np.testing.assert_array_equal(x[0,:3], data[0,:3]-data[0,3])
    np.testing.assert_array_equal(a[-1],data[-1,91])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    smoke() if parser.parse_args().smoke else run()
