"""Refit first DO sensor increments after omitting pairs of zone input columns."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

ROOT = Path('/home/jio/fcsrl_src/results')
OMIT = {'F': (), 'A': (0,), 'B': (2,), 'C': (0,2)}
CONTRASTS = [('A','F'),('A','B'),('B','F'),('C','B'),('C','A'),('F','P')]


def columns(zones):
    keep = np.ones(24,dtype=bool)
    for zone in zones:
        keep[[14+zone,19+zone]] = False
    return keep


def features(s,e,q):
    prior = np.concatenate((q[:,:1],q[:,:-1]),axis=1)
    return np.concatenate((s,e,q/1000,prior/1000),axis=2)


def smoke():
    q = np.arange(15.).reshape(1,3,5)
    x = features(np.zeros((1,3,5)),np.zeros((1,3,9)),q)
    np.testing.assert_equal(x[0,1,14:19],q[0,1]/1000)
    np.testing.assert_equal(x[0,1,19:],q[0,0]/1000)
    np.testing.assert_equal(np.where(~columns((0,2)))[0],[14,16,19,21])


def run(out):
    out.mkdir(exist_ok=False)
    raw = np.load(ROOT/'e1287/inputs.npz')
    order = raw['days'].argsort()
    days,s,e,q = [raw[k][order] for k in ('days','state','exo','zone')]
    x = features(s,e,q)
    dx = np.diff(s[:,:,2],axis=1)
    rows = []
    for f in range(3):
        start = 18+9*f
        train = np.arange(1,start-2)
        test = np.arange(start,start+9)
        xx = x[train,:-1].reshape(-1,24)
        yy = dx[train].ravel()
        test_x = x[test,8:92].reshape(-1,24)
        cur = s[test,8:92,2]
        truth = s[test,9:93,2]
        banks,cap = joblib.load(ROOT/f'e1322/models{f}.joblib')
        original = banks[1][2]
        pred,models = {},{}
        for arm,zones in OMIT.items():
            keep = columns(zones)
            reg = clone(original).set_params(monotonic_cst=np.asarray(original.monotonic_cst)[keep])
            reg.fit(xx[:,keep],yy)
            step = reg.predict(test_x[:,keep]).reshape(cur.shape)
            pred[arm] = np.clip(cur+step,0,cap[2])
            models[arm] = reg
        base = np.clip(cur+original.predict(test_x).reshape(cur.shape),0,cap[2])
        np.testing.assert_array_equal(pred['F'],base)
        archive = np.load(ROOT/f'e1357/fold{f}.npz')
        np.testing.assert_array_equal(archive['dates'],days[test])
        np.testing.assert_array_equal(pred['F'],archive['paths'][:,0,0,:,0,2])
        pred['P'] = cur
        joblib.dump(models,out/f'models{f}.joblib')
        np.savez_compressed(out/f'fold{f}.npz',train=days[train],dates=days[test],
                            times=np.arange(8,92),target=truth,**pred)
        for arm,values in pred.items():
            for date,a,y in zip(days[test],values,truth):
                high,observed = a>2,y>2
                rows.append((f,date,arm,abs(a-y).mean(),(high&observed).sum(),
                             (high&~observed).sum(),(~high&observed).sum()))
    daily = pd.DataFrame(rows,columns='fold date arm mae tp fp fn'.split())
    daily.to_csv(out/'daily.csv',index=False)
    w = daily.pivot(index=['fold','date'],columns='arm',values='mae')
    starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
    idx = (9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    rows = []
    for a,b in CONTRASTS:
        v = (w[a]-w[b]).values
        rows.append((a+'-'+b,v.mean(),*np.quantile(v[idx].mean(1),[.025,.975])))
    tab = pd.DataFrame(rows,columns='contrast mean lo hi'.split())
    tab.to_csv(out/'intervals.csv',index=False)
    print(tab.to_string(index=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'e1358')
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    if args.smoke:
        smoke()
    else:
        run(args.out)
