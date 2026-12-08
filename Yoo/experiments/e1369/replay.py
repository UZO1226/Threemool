"""Replay the frozen DO3 methods on the previous 45 development dates."""
import argparse
from pathlib import Path

import joblib
from sklearn.ensemble import HistGradientBoostingRegressor

import numpy as np
import pandas as pd

BASE = Path('/home/jio/fcsrl_src/results')
METHODS = ('P', 'C', 'G', 'J', 'LL')
CONTRASTS = ('G-C', 'G-P', 'LL-G', 'J-C', 'LL-J', 'LL-C', 'G-J')


STATE = ["nh4","no3","do1","do2","do3"]
EXO = ["q_in","temp","sin","cos","inf_s_nh","inf_s_nd","inf_x_nd","inf_s_s","inf_x_s"]
ZONES = [f"air{i}" for i in range(1,6)]


def gain(x, y):
    nonzero = x != 0
    if not nonzero.any():
        return 0.
    ratio = y[nonzero] / x[nonzero]
    order = np.argsort(ratio)
    weight = abs(x[nonzero][order]).cumsum()
    return np.clip(ratio[order[weight.searchsorted(weight[-1]/2)]], 0., 1.)


def slope(x, y):
    nz = x != 0
    if not nz.any():
        return 0.
    ratios = y[nz] / x[nz]
    order = np.argsort(ratios)
    cumulative = np.cumsum(np.abs(x[nz][order]))
    return ratios[order[np.searchsorted(cumulative, cumulative[-1]/2)]]


def outputs(tree, mode, s, e, q, last):
    t = np.arange(4, 92)
    water = s[:,t,4]
    predictions = []
    for air in (q[:,t], q[:,t-1]):
        x = np.concatenate([s[:,t], e[:,t], air/1000, q[:,t-1]/1000], axis=-1)
        if mode == 'LL':
            x = x[..., [*range(14),18,23]]
        predictions.append(water + tree.predict(x.reshape(-1,x.shape[-1])).reshape(water.shape))
    residual = s[:,t+1,4] - np.clip(predictions[0], 0, last)
    bias = np.lib.stride_tricks.sliding_window_view(residual[:,:-1], 4, axis=1).mean(-1)
    return np.clip(np.array(predictions)[:,:,4:] + bias, 0, last)


def threshold(u, count):
    if count == 0:
        return np.inf
    if count == u.size:
        return -np.inf
    values, counts = np.unique(u, return_counts=True)
    candidates = np.r_[-np.inf, values]
    remaining = np.r_[u.size, u.size-np.cumsum(counts)]
    index = np.lexsort((remaining, abs(remaining-count)))[0]
    return candidates[index]


def apply(current, direct, mask):
    return np.where(mask, direct, current)


def smoke():
    u = np.array([2., 2., 4., 4.])
    assert threshold(u, 0) == np.inf and threshold(u, 4) == -np.inf
    assert threshold(u, 2) == 2. and threshold(u, 3) == 2.
    assert threshold(u, 1) == 4.
    np.testing.assert_equal(apply(np.ones(4), np.arange(4), u>2), [1., 1., 2., 3.])
    assert gain(np.ones(2), np.array([-1.,3.])) == 0.
    assert slope(np.ones(2), np.array([-1.,3.])) == -1.


def fit_local(s, e, q):
    t = np.arange(95)
    inputs = np.concatenate([s[:,t], e[:,t], q[:,t,4:5]/1000,
                             q[:,np.maximum(0,t-1),4:5]/1000], axis=-1)
    tree = HistGradientBoostingRegressor(max_iter=100, learning_rate=.08, max_leaf_nodes=15,
        min_samples_leaf=20, random_state=0, early_stopping=False, monotonic_cst=[0]*14+[1,1])
    tree.fit(inputs.reshape(-1,16), np.diff(s[:,:,4],axis=1).ravel())
    return tree, max(1., 1.2*s[:,:,4].max())


def evaluate(dest):
    dates = np.sort(np.load(BASE/'e1260/locked.npz')['days'])[23:68]
    assert len(np.unique(dates)) == 45
    assert not np.intersect1d(dates,np.load(BASE/'e1287/inputs.npz')['days']).size
    table = pd.read_pickle(BASE/'e139/main/prefix148/prepared/data.pkl')['data']
    days = [table.loc[d] for d in dates]
    assert all(len(day)==96 and day.index.is_unique and
               np.all(np.diff(day.index.values)==np.timedelta64(15,'m')) for day in days)
    state, exo, zone = (np.stack([day[cols].to_numpy(float) for day in days])
                        for cols in (STATE, EXO, ZONES))
    dest.mkdir(exist_ok=False)
    daily, activity = [], []
    for f in range(3):
        start = 16+9*f
        train = slice(1,start)
        block = slice(start,start+11)
        local, cap = fit_local(state[train],exo[train],zone[train])
        joblib.dump(local,dest/f'model{f}.joblib')
        s,e,q = state[block],exo[block],zone[block]
        p, truth = s[:,8:92,4],s[:,9:93,4]
        pair = outputs(local,'LL',s,e,q,cap)
        displacement = pair[0]-pair[1]
        flow = q[:,8:92,4]-q[:,7:91,4]
        target = (truth-p)[:2]
        beta = slope(flow[:2],target)
        alpha = gain(displacement[:2],target)
        direct = p + beta*flow
        ll = p + alpha*displacement
        changed = ll != p
        k = changed[:2].sum()
        cut = threshold(abs(flow[:2]), k)
        large = abs(flow)>cut
        pred = np.stack([p,direct,apply(p,direct,large),apply(p,direct,changed),ll])[:,2:]
        errors = abs(pred-truth[2:])
        np.testing.assert_allclose(errors[4]-errors[1],(errors[4]-errors[3])+(errors[3]-errors[1]),atol=1e-14)
        np.savez_compressed(dest/f'fold{f}.npz',dates=dates[block],train=dates[train],t=np.arange(8,92),
                            cap=cap,alpha=alpha,beta=beta,flow=flow,pair=pair,cut=cut,methods=METHODS,
                            target_count=k,large=large,changed=changed,pred=pred,truth=truth[2:])
        for j,date in enumerate(dates[block][2:]):
            daily.append(dict(fold=f,date=date,**dict(zip(METHODS,errors[:,j].mean(1)))))
        g,jmask=large[2:],changed[2:]
        activity.append((f,cut,k,large[:2].sum(),g.sum(),jmask.sum(),(g&jmask).sum(),(g|jmask).sum()))
    table = pd.DataFrame(daily)
    table.to_csv(dest/'daily.csv',index=False)
    pd.DataFrame(activity,columns=['fold','cut','target','calibrated','G','J','both','either']).to_csv(dest/'activity.csv',index=False)
    starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
    idx = (9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    rows=[]
    for name in METHODS+CONTRASTS:
        if '-' in name:
            left,right=name.split('-')
            values=(table[left]-table[right]).to_numpy()
        else:
            values=table[name].to_numpy()
        rows.append((name,values.mean(),*np.quantile(values[idx].mean(1),[.025,.975])))
    report=pd.DataFrame(rows,columns=['measure','estimate','lo','hi'])
    report.to_csv(dest/'intervals.csv',index=False)
    print(report.to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--out',type=Path,default=BASE/'e1369')
    args=parser.parse_args()
    if args.smoke:
        smoke()
    else:
        evaluate(args.out)
