"""Evaluate the order of recorded airflow before and after a measured outcome."""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path('/home/jio/fcsrl_src/results')
MODES = ('base', 'before', 'after', 'both', 'persistence')
PAIRS = ((1,0),(1,2),(2,0),(3,1))


def inputs(s,e,q,d,t):
    total = q.sum(-1)
    before = total[d[:,None],t[:,None]+np.arange(4)]
    after = total[d[:,None],t[:,None]+np.arange(5,9)]
    pre_mean = before.mean(1,keepdims=True)
    common = np.column_stack((s[d,t],s[d,t]-s[d,t-1],s[d,t-1]-s[d,t-2],
                              e[d,t],q[d,t-1],pre_mean))
    pre = before[:,:3]-pre_mean
    post = after[:,:3]-after.mean(1,keepdims=True)
    return common,np.column_stack((common,pre)),np.column_stack((common,post)),np.column_stack((common,pre,post))


def smoke():
    rng = np.random.default_rng(1)
    s,e,q = [rng.normal(size=(1,12,n)) for n in (5,9,5)]
    d,t = np.array([0]),np.array([3])
    ref = inputs(s,e,q,d,t)
    for mode,x in enumerate(inputs(s,e,q+np.eye(12)[7][None,:,None],d,t)):
        np.testing.assert_array_equal(ref[mode],x)
    q[:,8:12,:] += 3
    for a,b in zip(ref,inputs(s,e,q,d,t)):
        np.testing.assert_allclose(a,b,atol=1e-12)
    q[:,8,:] += 4
    new = inputs(s,e,q,d,t)
    np.testing.assert_array_equal(ref[1],new[1])
    assert np.any(ref[2]!=new[2])


def run(out):
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    z = np.load(ROOT/'e1287/inputs.npz')
    order = np.argsort(z['days'])
    dates,s,e,q = [z[k][order] for k in ('days','state','exo','zone')]
    rows = []
    for f in range(3):
        start = 18+9*f
        train = np.arange(1,start-2)
        dt = np.repeat(train,85)
        tt = np.tile(np.arange(3,88),len(train))
        d = np.repeat(np.arange(start,start+9),22)
        t = np.tile(np.arange(3,88,4),9)
        target = s[dt,tt+4]-s[dt,tt]
        truth = s[d,t+4]
        forecasts = []
        for x,xt in zip(inputs(s,e,q,dt,tt),inputs(s,e,q,d,t)):
            mu,sd = x.mean(0),x.std(0)
            sd[np.ptp(x,axis=0)==0] = 1
            model = Ridge(alpha=1,solver='svd').fit((x-mu)/sd,target)
            forecasts.append(np.maximum(0,s[d,t]+model.predict((xt-mu)/sd)))
        pred = np.stack([*forecasts,s[d,t]])
        np.savez_compressed(out/f'fold{f}.npz',days=dates[d],train=dates[train],t=t,truth=truth,pred=pred)
        for day in np.unique(d):
            mask = d==day
            y = truth[mask]
            for m,name in enumerate(MODES):
                p = pred[m,mask]
                rows.append((dates[day],f,name,np.mean(abs(p[:,0]-y[:,0])),
                             np.mean(abs(p[:,2:].max(1)-y[:,2:].max(1)))))
    daily = pd.DataFrame(rows,columns=['day','fold','model','nh4','max_do'])
    daily.to_csv(out/'daily.csv',index=False)
    starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
    idx = (9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    results = []
    for metric in ('nh4','max_do'):
        table = daily.pivot(index='day',columns='model',values=metric).sort_index()
        for left,right in PAIRS:
            a,b = MODES[left],MODES[right]
            delta = (table[a]-table[b]).values
            results.append((metric,a,b,delta.mean(),*np.quantile(delta[idx].mean(1),[.025,.975])))
    summary = pd.DataFrame(results,columns='metric arm ref mean lo hi'.split())
    summary.to_csv(out/'intervals.csv',index=False)
    print(daily.groupby('model')[['nh4','max_do']].mean().to_string())
    print(summary.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    if parser.parse_args().smoke:
        smoke()
    else:
        run(Path(os.getenv('E1330_OUT',ROOT/'e1330')))
