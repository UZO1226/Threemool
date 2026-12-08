"""Forecast under recorded aeration with a paired model contrast for the third DO."""
import argparse
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'e30'))
from surrogate_dw import features

ROOT = Path('/home/jio/fcsrl_src/results')
OUT = Path(os.getenv('E1324_OUT',ROOT/'e1324'))
ARMS = ('mapped','hold','plus','minus')
ORIGINS = np.arange(3,92)


def path(bank, hi, initial, exo, air, previous, replacement=None):
    state = initial.copy()
    steps = []
    for h in range(4):
        x = features(state, exo[:,h], air[:,h], previous)
        delta = np.column_stack([tree.predict(x) for tree in bank])
        state = np.clip(state + delta, 0, hi)
        if replacement is not None:
            state[:,4] = replacement[:,h]
        steps.append(state)
        previous = air[:,h]
    return np.stack(steps,axis=1)


def forecast(bank, hi, initial, exo, air, previous):
    native = path(bank,hi,initial,exo,air,previous)
    fixed = np.repeat(previous[:,None],4,axis=1)
    reference = path(bank,hi,initial,exo,fixed,previous)
    difference = native[...,4] - reference[...,4]
    hybrid = []
    for sign in (0,1,-1):
        oxygen = np.maximum(0,initial[:,4:5]+sign*difference)
        hybrid.append(path(bank,hi,initial,exo,air,previous,oxygen))
    return np.stack([native,*hybrid]), reference


def summarize(pred, actual, initial, dates):
    rows, alerts = [], []
    safe = initial[...,2:].max(-1)<=2
    for j, arm in enumerate(ARMS):
        for i,date in enumerate(dates):
            y = actual[i,:,-1]
            yhat = pred[j,i,:,-1]
            row = [date,i//9,arm]
            for read in (lambda a:a[...,4],lambda a:a[...,0],lambda a:a[...,2:].max(-1)):
                row.append(np.abs(read(yhat)-read(y)).mean())
            for k in range(3):
                truth = y[:,2+k]>2
                alarm = yhat[:,2+k]>2
                tp = (safe[i]&truth&alarm).sum()
                fp = (safe[i]&~truth&alarm).sum()
                alerts.append((date,i//9,arm,k+1,(safe[i]&truth).sum(),tp,fp))
                if k==2:
                    row.append(tp-fp)
            rows.append(row)
    daily = pd.DataFrame(rows,columns='date fold arm do3_mae nh4_mae max_do_mae do3_net'.split())
    daily.to_csv(OUT/'daily.csv',index=False)
    pd.DataFrame(alerts,columns='date fold arm zone positive tp fp'.split()).to_csv(OUT/'alerts.csv',index=False)
    rng = np.random.default_rng(0)
    starts = rng.integers(0,9,(3000,3,3))
    draws = (9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(3000,27)
    rows = []
    for col in ('do3_mae','do3_net','nh4_mae','max_do_mae'):
        x = daily.pivot(index='date',columns='arm',values=col)
        for base in ('hold','minus','mapped'):
            diff = (x.plus-x[base]).values
            lo,hi = np.quantile(diff[draws].mean(1),[.025,.975])
            rows.append((col,base,x.plus.mean(),x[base].mean(),diff.mean(),lo,hi))
    df = pd.DataFrame(rows,columns='metric baseline plus_value baseline_value diff lo hi'.split())
    df.to_csv(OUT/'contrasts.csv',index=False)
    print(df.to_string(index=False))


def run():
    OUT.mkdir(exist_ok=True)
    if any(OUT.iterdir()):
        raise FileExistsError(OUT)
    blocks, targets, anchors, dates, stats = [], [], [], [], []
    with np.load(ROOT/'e1287/inputs.npz') as z:
        all_days, s, e, q = [z[k] for k in ('days','state','exo','zone')]
    for fold in range(3):
        old = np.load(ROOT/f'e1323/fold{fold}.npz')
        banks, hi = joblib.load(ROOT/f'e1322/models{fold}.joblib')
        eval_dates = old['dates']
        days = np.repeat([np.flatnonzero(all_days==d).item() for d in eval_dates],89)
        origins = np.tile(ORIGINS,len(eval_dates))
        times = origins[:,None]+np.arange(4)
        initial = s[days,origins]
        pred, ref = forecast(banks[1],hi,initial,e[days[:,None],times],q[days[:,None],times],q[days,origins-1])
        shape = (len(eval_dates),89,4,5)
        pred, ref = pred.reshape((4,*shape)),ref.reshape(shape)
        actual = s[days[:,None],times+1].reshape(shape)
        np.testing.assert_array_equal(actual,old['truth'])
        for j,name in enumerate(('mapped','hold_do3')):
            np.testing.assert_array_equal(pred[j],old['pred'][list(old['arms']).index(name)])
        d = pred[0,...,4]-ref[...,4]
        for h in range(4):
            v = d[:,:,h]
            stats.append((fold,h+1,v.size,np.count_nonzero(v),abs(v).mean(),abs(v).max()))
        assert np.isfinite(pred).all() and np.isfinite(ref).all()
        np.savez_compressed(OUT/f'fold{fold}.npz',dates=eval_dates,arms=ARMS,pred=pred,reference=ref,
                            truth=actual,initial=initial.reshape(len(eval_dates),89,5))
        blocks.append(pred)
        targets.append(actual)
        anchors.append(initial.reshape(len(eval_dates),89,5))
        dates.extend(eval_dates)
    pd.DataFrame(stats,columns='fold step n nonzero mean_abs max_abs'.split()).to_csv(OUT/'response.csv',index=False)
    summarize(np.concatenate(blocks,axis=1),np.concatenate(targets),np.concatenate(anchors),dates)


def smoke():
    class Change:
        def __init__(self,j):
            self.j = j
        def predict(self,x):
            return x[:,14+self.j]-x[:,19+self.j]
    bank = [Change(j) for j in range(5)]
    oxygen = np.full((1,5),8.)
    previous = np.full((1,5),1000.)
    air = np.repeat(previous[:,None],4,axis=1)
    exo = np.ones((1,4,9))
    hi = np.full(5,100.)
    pred, ref = forecast(bank,hi,oxygen,exo,air,previous)
    np.testing.assert_array_equal(pred,np.broadcast_to(ref,pred.shape))
    air[0,1:,4] = [2000.,4000.,3000.]
    pred, ref = forecast(bank,hi,oxygen,exo,air,previous)
    np.testing.assert_array_equal(pred[2,0,:,4],[8,9,11,10])
    np.testing.assert_array_equal(pred[3,0,:,4],[8,7,5,6])
    np.testing.assert_array_equal(ref[0,:,4],[8]*4)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    smoke() if parser.parse_args().smoke else run()
