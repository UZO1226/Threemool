"""Calibrate a frozen DO3 transition from the last four completed observations."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path('/home/jio/fcsrl_src/results')
MODES = ('FF', 'LL')
METHODS = ('none', 'recent', 'previous')


def offsets(errors, day, origin):
    past = origin[:, None] + np.arange(-4, 0)
    return np.stack([np.zeros(len(day)), errors[day[:, None], past].mean(1),
                     errors[day[:, None]-1, past].mean(1)])


def update(state, increments, bias, cap):
    next_state = state + increments
    next_state[:, 4] += bias
    return np.clip(next_state, 0, cap)


def smoke():
    errors = np.arange(24).reshape(3, 8)
    got = offsets(errors, np.array([2]), np.array([5]))
    np.testing.assert_equal(got[:, 0], [0, 18.5, 10.5])
    errors[2, 5:] += 900
    np.testing.assert_equal(offsets(errors, np.array([2]), np.array([5])), got)
    state = np.ones((1, 5))
    np.testing.assert_equal(update(state, state, np.array([-.75]), 1.5)[0, 4], 1.25)


def features(water, external, air, previous):
    return np.concatenate([water, external, air/1000, previous/1000], axis=-1)


def columns(x, k):
    return x[:, [*range(14), 14+k, 19+k]]


def evaluate(out):
    raw = np.load(ROOT/'e1287/inputs.npz')
    order = raw['days'].argsort()
    dates, state, exo, flow = [raw[k][order] for k in ('days','state','exo','zone')]
    out.mkdir(exist_ok=False)
    daily_rows = []
    for fold in range(3):
        ref = np.load(ROOT/f'e1360/fold{fold}.npz')
        bank, cap = joblib.load(ROOT/f'e1322/models{fold}.joblib')
        local = joblib.load(ROOT/f'e1326/models{fold}.joblib')['local']
        first = 18+9*fold
        # Only the previous observation day and evaluation dates enter calibration.
        sl = slice(first-1,first+9)
        air = flow[sl,:-1]
        prev_air = flow[sl,np.maximum(0,np.arange(95)-1)]
        history = features(state[sl,:-1],exo[sl,:-1],air,prev_air).reshape(-1,24)
        d, t = np.indices((9,84)).reshape(2,-1)
        t += 8
        day = first+d
        np.testing.assert_equal(dates[day[::84]], ref['dates'])
        fold_paths = []
        fold_bias = []
        for mode_index, mode in enumerate(MODES):
            predictors = list(bank[1])
            if mode=='LL':
                predictors[3:] = local[1:]
            inputs = history if mode=='FF' else columns(history,4)
            delta = predictors[4].predict(inputs).reshape(10,95)
            one_error = state[sl,1:,4] - np.clip(state[sl,:-1,4]+delta,0,cap[4])
            bias = offsets(one_error,d+1,t)
            fold_bias.append(bias.reshape(3,9,84))
            paths = []
            for j, method in enumerate(METHODS):
                arms = []
                for arm, scale in enumerate((1.,.98)):
                    w = state[day,t]
                    previous = flow[day,t-1]
                    steps = []
                    for h in range(4):
                        air = flow[day,t+h]*scale
                        x = features(w,exo[day,t+h],air,previous)
                        dx = np.column_stack([tree.predict(columns(x,k) if mode=='LL' and k>=3 else x)
                                              for k,tree in enumerate(predictors)])
                        w = update(w,dx,bias[j],cap)
                        previous = air
                        steps.append(w)
                    arms.append(np.stack(steps,axis=1).reshape(9,84,4,5))
                p = np.stack(arms,axis=1)
                if method=='none':
                    np.testing.assert_equal(p,ref['paths'][:,mode_index*3])
                paths.append(p)
                actual = state[day[:,None],t[:,None]+np.arange(1,5),4].reshape(9,84,4)
                mae = abs(p[:,0,:,:,-1]-actual).mean(axis=1)
                values = {'mae15':mae[:,0], 'mae60':mae[:,3]}
                for label, flags in [('do',p[...,2:].max(-1)>2),('nh',p[...,0]>4)]:
                    cut_only = (flags[:,1]&~flags[:,0]).sum((1,2))
                    log_only = (flags[:,0]&~flags[:,1]).sum((1,2))
                    values[label+'_cut_only'] = cut_only
                    values[label+'_log_only'] = log_only
                    values[label+'_min'] = 15*(cut_only-log_only)/84
                for metric, vals in values.items():
                    daily_rows.extend(zip([fold]*9,ref['dates'],[mode]*9,[method]*9,[metric]*9,vals))
            fold_paths.append(paths)
            for h in (1,4):
                hold = abs(state[day,t,4]-state[day,t+h,4]).reshape(9,84).mean(1)
                daily_rows.extend(zip([fold]*9,ref['dates'],[mode]*9,['hold']*9,[f'mae{15*h}']*9,hold))
        np.savez_compressed(out/f'fold{fold}.npz',dates=ref['dates'],t=ref['t'],modes=MODES,
                            methods=METHODS,arms=['logged','reduced'],paths=fold_paths,bias=fold_bias)
    daily = pd.DataFrame(daily_rows,columns=['fold','date','mode','method','metric','value'])
    daily.to_csv(out/'daily.csv',index=False)
    starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
    ix = (9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    records = []
    for (mode,metric), group in daily.groupby(['mode','metric']):
        table = group.pivot(index=['fold','date'],columns='method',values='value')
        if metric=='mae60':
            for baseline in ('none','hold','previous'):
                table['recent_minus_'+baseline] = table.recent-table[baseline]
        for method in table:
            values = table[method].to_numpy()
            records.append((mode,metric,method,values.mean(),*np.quantile(values[ix].mean(1),[.025,.975])))
    report = pd.DataFrame(records,columns=['mode','metric','method','mean','lo','hi'])
    report.to_csv(out/'intervals.csv',index=False)
    print(report[report.metric.isin(['mae60','do_min','nh_min'])].to_string(index=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--out',type=Path,default=ROOT/'e1362')
    args = parser.parse_args()
    if args.smoke:
        smoke()
    else:
        evaluate(args.out)
