"""One-slope DO3 predictions at two airflow lags and a sensor-only control."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/home/jio/fcsrl_src/results')
METHODS = ('C', 'L', 'D', 'P', 'LL')
CONTRASTS = ('C-P', 'L-P', 'LL-C', 'C-L', 'L-D', 'D-P')


def slope(x, y):
    nz = x != 0
    if not nz.any():
        return 0.
    ratios = y[nz] / x[nz]
    order = np.argsort(ratios)
    cumulative = np.cumsum(np.abs(x[nz][order]))
    return ratios[order[np.searchsorted(cumulative, cumulative[-1]/2)]]


def changes(q, s, t):
    return np.stack([q[:, t]-q[:, t-1], q[:, t-1]-q[:, t-2], s[:, t]-s[:, t-1]])


def smoke():
    assert slope(np.ones(2), np.array([-2., 4.])) == -2.
    assert slope(np.array([20., 0.]), np.array([1., -9.])) == .05
    assert slope(np.zeros(2), np.ones(2)) == 0.
    q = np.array([[1., 3., 7., 100.]])
    s = np.array([[0., 0., 1., 10.]])
    np.testing.assert_equal(changes(q, s, np.array([2])).ravel(), [4., 2., 1.])


def evaluate(out):
    out.mkdir(exist_ok=False)
    raw = np.load(ROOT/'e1287/inputs.npz')
    order = raw['days'].argsort()
    t = np.arange(8, 92)
    daily, strata = [], []
    all_size, all_error = [], []
    for f in range(3):
        ref = np.load(ROOT/f'e1366/fold{f}.npz')
        rows = order[16+9*f:27+9*f]
        dates = raw['days'][rows]
        np.testing.assert_array_equal(dates, ref['dates'])
        q, s = raw['zone'][rows], raw['state'][rows,:,4]
        x = changes(q[...,4], s, t)
        p = s[:,t]
        target = s[:,t+1]
        y = target-p
        np.testing.assert_array_equal(p, ref['current'])
        np.testing.assert_array_equal(target, ref['truth'])
        coeff = np.array([slope(v[:2], y[:2]) for v in x])
        linear = p[None,2:] + coeff[:,None,None]*x[:,2:]
        pred = np.concatenate([linear,p[None,2:],ref['pred'][1,0][None]])
        error = np.abs(pred-target[None,2:])
        size = abs(q[2:,t]-q[2:,t-1]).sum(-1)
        np.savez_compressed(out/f'fold{f}.npz', dates=dates,t=t,methods=METHODS,coeff=coeff,
                            features=x,truth=target,pred=pred,size=size,cap=ref['cap'])
        all_size.append(size)
        all_error.append(error)
        for j, date in enumerate(dates[2:]):
            daily.append(dict(fold=f,date=date,**dict(zip(METHODS,error[:,j].mean(1)))))
    table = pd.DataFrame(daily)
    table.to_csv(out/'daily.csv', index=False)
    starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
    ix = (9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    records = []
    for measure in METHODS+CONTRASTS:
        if '-' in measure:
            a,b = measure.split('-')
            values = (table[a]-table[b]).to_numpy()
        else:
            values = table[measure].to_numpy()
        records.append((measure,values.mean(),*np.quantile(values[ix].mean(1),[.025,.975])))
    report = pd.DataFrame(records,columns=['measure','estimate','lo','hi'])
    report.to_csv(out/'intervals.csv',index=False)
    sizes = np.concatenate(all_size)
    err = np.concatenate(all_error,axis=1)
    cut = np.quantile(sizes,[.5,.9])
    bins = np.digitize(sizes, cut)
    for k, label in enumerate(('lower50','middle40','upper10')):
        keep = bins==k
        strata.append(dict(group=label,n=keep.sum(),min_change=sizes[keep].min(),
                           max_change=sizes[keep].max(),**dict(zip(METHODS,err[:,keep].mean(1)))))
    pd.DataFrame(strata).to_csv(out/'strata.csv',index=False)
    print(report.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=ROOT/'e1367')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.smoke:
        smoke()
    else:
        evaluate(args.out)
