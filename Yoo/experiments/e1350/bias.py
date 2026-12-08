"""Evaluate lead-specific DO3 corrections using only preceding observation days."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path('/home/jio/fcsrl_src/results')
ORIGINS = np.arange(7, 84, 4)
METRICS = ('max_mae','do3_mae','do3_bias','mismatch_minutes','exceed_minutes')


def corrections(residual):
    # Axes are calibration day, start time and forecast lead.
    phase = residual.mean(0)
    return np.stack((np.zeros_like(phase), np.broadcast_to(phase.mean(0), phase.shape), phase))


def smoke():
    residual = np.arange(24.).reshape(2,3,4)
    zero, pooled, matched = corrections(residual)
    np.testing.assert_equal(zero, np.zeros((3,4)))
    np.testing.assert_equal(pooled[0], residual.mean((0,1)))
    np.testing.assert_equal(pooled[0], pooled[2])
    np.testing.assert_equal(matched[1], (residual[0,1]+residual[1,1])/2)


def replay(model, upper, day, u, state, flow, exo):
    st, previous = state[day,u+1], flow[day,u]
    predictions = []
    for step in range(1,9):
        t = u+step
        current = flow[day,t]
        inputs = np.column_stack((st,exo[day,t],current/1000,previous/1000))
        delta = np.column_stack([reg.predict(inputs) for reg in model])
        st = np.clip(st+delta,0,upper)
        predictions.append(st[:,4])
        previous = current
    return np.stack(predictions,1)


def scores(pred, obs):
    top = pred.max(-1)
    actual = obs.max(-1)
    event = top>2
    diff = pred[...,2]-obs[...,2]
    return (abs(top-actual).mean(),abs(diff).mean(),diff.mean(),
            ((event!=(actual>2)).sum(-1)*15).mean(),(event.sum(-1)*15).mean())


def run(out):
    out.mkdir(exist_ok=False)
    with np.load(ROOT/'e1287/inputs.npz') as raw:
        sort = raw['days'].argsort()
        days,state,flow,exo = [raw[k][sort] for k in ('days','state','zone','exo')]
    rows = []
    for f in range(3):
        with np.load(ROOT/f'e1347/fold{f}.npz') as old:
            dates = old['dates'].reshape(9,20)[:,0]
            np.testing.assert_equal(np.tile(ORIGINS,9),old['u'])
            np.testing.assert_equal(old['dates'],dates.repeat(20))
            paths = old['paths'][[4,0]].reshape(2,9,20,8,5)
            last_train = max(old['train'])
        target = days.searchsorted(dates)
        calibration = target[:,None]-[2,1]
        assert np.all(days[calibration] < dates[:,None]) and min(days[calibration].ravel())>last_train
        history, inverse = np.unique(calibration,return_inverse=True)
        d = history.repeat(20)
        u = np.tile(ORIGINS,len(history))
        bank,upper = joblib.load(ROOT/f'e1322/models{f}.joblib')
        hist_pred = replay(bank[1],upper,d,u,state,flow,exo)
        hist_obs = state[d[:,None],u[:,None]+np.arange(2,10),4]
        err = (hist_obs-hist_pred).reshape(len(history),20,8)
        offsets = np.stack([corrections(err[pair]) for pair in inverse.reshape(9,2)])
        for i,day in enumerate(target):
            obs = state[day,ORIGINS[:,None]+np.arange(2,10),2:]
            held = np.repeat(state[day,ORIGINS+1,2:][:,None],8,axis=1)
            rows.append((f,dates[i],'K',*scores(held,obs)))
            for arm,model_path in zip(('L','F'),paths):
                for label,offset in zip(('N','C','T'),offsets[i]):
                    pred = model_path[i,...,2:].copy()
                    pred[...,2] = np.maximum(0,pred[...,2]+offset)
                    rows.append((f,dates[i],arm+label,*scores(pred,obs)))
        np.savez_compressed(out/f'fold{f}.npz',dates=dates,history=days[history],
                            calibration=days[calibration],hist_pred=hist_pred.reshape(-1,20,8),
                            offsets=offsets,u=ORIGINS)
    daily = pd.DataFrame(rows,columns=['fold','date','arm',*METRICS])
    daily.to_csv(out/'daily.csv',index=False)
    starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
    indices = (9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    intervals = []
    for metric in METRICS:
        frame = daily.pivot(index=['fold','date'],columns='arm',values=metric)
        if metric=='exceed_minutes':
            contrasts = {f'F{k}-L{k}':frame['F'+k]-frame['L'+k] for k in 'NCT'}
            contrasts.update({k+'-N_effect':contrasts[f'F{k}-L{k}']-contrasts['FN-LN'] for k in 'CT'})
        else:
            contrasts = {a+'-'+b:frame[a]-frame[b] for a,b in
                         [('LC','LN'),('LC','K'),('LT','LN'),('LT','LC'),('LN','K')]}
        for name,series in contrasts.items():
            v = series.to_numpy()
            intervals.append((metric,name,v.mean(),*np.quantile(v[indices].mean(1),[.025,.975])))
    table = pd.DataFrame(intervals,columns=['metric','contrast','mean','lo','hi'])
    table.to_csv(out/'intervals.csv',index=False)
    print(table.to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'e1350')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    smoke() if args.smoke else run(args.out)
