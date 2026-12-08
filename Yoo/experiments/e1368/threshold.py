"""Compare when a recorded airflow correction is applied at fixed magnitude."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path('/home/jio/fcsrl_src/results')
METHODS = ('P', 'C', 'G', 'J', 'LL')
CONTRASTS = ('G-C', 'G-P', 'LL-G', 'J-C', 'LL-J', 'LL-C', 'G-J')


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


def evaluate(dest):
    dest.mkdir(exist_ok=False)
    daily, activity = [], []
    for f in range(3):
        old = np.load(BASE/f'e1366/fold{f}.npz')
        ref = np.load(BASE/f'e1367/fold{f}.npz')
        np.testing.assert_array_equal(old['dates'], ref['dates'])
        np.testing.assert_array_equal(ref['t'], np.arange(8,92))
        p = old['current']
        displacement = old['pair'][1,0]-old['pair'][1,1]
        ll = p + old['weights'][1,0] * displacement
        np.testing.assert_array_equal(ll[2:],ref['pred'][4])
        size = np.abs(ref['features'][0])
        changed = ll != p
        k = changed[:2].sum()
        cut = threshold(size[:2], k)
        large = size > cut
        direct = ref['pred'][0]
        pred = np.stack([p[2:], direct, apply(p[2:],direct,large[2:]),
                         apply(p[2:],direct,changed[2:]), ll[2:]])
        errors = np.abs(pred-ref['truth'][None,2:])
        np.testing.assert_allclose(errors[4]-errors[1],(errors[4]-errors[3])+(errors[3]-errors[1]),atol=1e-14)
        np.savez_compressed(dest/f'fold{f}.npz',dates=ref['dates'],t=ref['t'],cut=cut,methods=METHODS,
                            target_count=k,large=large,changed=changed,pred=pred,truth=ref['truth'][2:])
        for j,date in enumerate(ref['dates'][2:]):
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
    parser.add_argument('--out',type=Path,default=BASE/'e1368')
    args=parser.parse_args()
    if args.smoke:
        smoke()
    else:
        evaluate(args.out)
