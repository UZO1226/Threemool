"""Test a frozen airflow schedule with separately fitted direct forecasts."""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path('/home/jio/fcsrl_src/results')
MODELS = ('ordered', 'mean', 'persistence')
METRICS = ('nh4', 'max_do')


def features(history, flow, h, ordered):
    prefix = flow[:, :h]
    average = prefix.mean(axis=1, keepdims=True)
    parts = [history, average]
    if ordered:
        parts.append(prefix[:, :-1]-average)
    return np.column_stack(parts)


def origin(state, exo, zone, d, t):
    return np.column_stack((state[d,t], state[d,t]-state[d,t-1], state[d,t-1]-state[d,t-2],
                            exo[d,t], zone[d,t-1]))


def endpoints(states):
    return np.stack((states[...,0], states[...,2:].max(-1)), axis=-1)


def smoke():
    history = np.ones((2,2))
    q = np.array([[1.,2.,4.,9.],[9.,4.,2.,1.]])
    np.testing.assert_array_equal(features(history,q,4,False)[0],features(history,q,4,False)[1])
    np.testing.assert_array_equal(features(history,q,4,True)[:,-3:],q[:,:3]-4)
    np.testing.assert_array_equal(features(history,q,1,True),features(history,q,1,False))
    altered = q.copy()
    altered[:,2:] = 100
    np.testing.assert_array_equal(features(history,q,2,True),features(history,altered,2,True))


def run(out):
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    raw = np.load(ROOT/'e1287/inputs.npz')
    order = raw['days'].argsort()
    days,state,exo,zone = [raw[k][order] for k in ('days','state','exo','zone')]
    total = zone.sum(-1)
    rows = []
    for f in range(3):
        frozen = np.load(ROOT/f'e1328/fold{f}.npz')
        start = 18+9*f
        train_days = np.arange(1,start-2)
        dt = np.repeat(train_days,89)
        tt = np.tile(np.arange(3,92),len(train_days))
        d = np.searchsorted(days,frozen['days'])
        t = frozen['t']
        np.testing.assert_array_equal(days[d], frozen['days'])
        np.testing.assert_array_equal(d, np.repeat(np.arange(start,start+9),23))
        np.testing.assert_array_equal(t, np.tile(np.arange(3,92,4),9))
        train_history = origin(state,exo,zone,dt,tt)
        test_history = origin(state,exo,zone,d,t)
        train_flow = total[dt[:,None],tt[:,None]+np.arange(4)]
        identity = total[d[:,None],t[:,None]+np.arange(4)]
        selected = np.take_along_axis(identity,frozen['orders'][frozen['joint']],axis=1)
        np.testing.assert_allclose(identity.sum(1),selected.sum(1))
        truth = state[d[:,None],t[:,None]+np.arange(1,5)]
        pred = np.empty((3,2,len(t),4,5))
        for h in range(1,5):
            target = state[dt,tt+h]-state[dt,tt]
            for m in range(2):
                x = features(train_history,train_flow,h,m==0)
                mu,sd = x.mean(0),x.std(0)
                sd[np.ptp(x,axis=0)==0] = 1
                model = Ridge(alpha=1,solver='svd').fit((x-mu)/sd,target)
                for c,q in enumerate((identity,selected)):
                    test = features(test_history,q,h,m==0)
                    pred[m,c,:,h-1] = np.maximum(0,state[d,t]+model.predict((test-mu)/sd))
            pred[2,:,:,h-1] = state[d,t]
        np.testing.assert_array_equal(pred[0,:,:,0],pred[1,:,:,0])
        np.testing.assert_allclose(pred[1,0,:,-1],pred[1,1,:,-1],atol=1e-10)
        np.savez_compressed(out/f'fold{f}.npz',pred=pred,truth=truth,days=days[d],train=days[train_days],t=t)
        y = endpoints(truth)
        p = endpoints(pred)
        for day in np.unique(d):
            mask = d==day
            for j,metric in enumerate(METRICS):
                for m,model in enumerate(MODELS):
                    mae = np.abs(p[m,0,mask,:,j]-y[mask,:,j]).mean()
                    rows.append((days[day],f,metric,'mae',model,mae))
                    for c,cmd in enumerate(('identity','selected')):
                        minutes = 15*(p[m,c,mask,:,j]>(4,2)[j]).sum(1).mean()
                        rows.append((days[day],f,metric,cmd,model,minutes))
    daily = pd.DataFrame(rows,columns='day fold metric measure model value'.split())
    daily.to_csv(out/'daily.csv',index=False)
    starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
    idx = (9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    estimates = []
    for metric, table in daily.groupby('metric'):
        values = table.pivot(index='day',columns=['measure','model'],values='value').sort_index()
        for ref in ('mean','persistence','identity'):
            if ref=='identity':
                v = values['selected','ordered']-values['identity','ordered']
            else:
                v = values['mae','ordered']-values['mae',ref]
            arr = v.values
            estimates.append((metric,ref,arr.mean(),*np.quantile(arr[idx].mean(1),[.025,.975])))
    summary = pd.DataFrame(estimates,columns='metric reference estimate lo hi'.split())
    summary.to_csv(out/'summary.csv',index=False)
    print(summary.to_string(index=False))
    print(daily.groupby(['metric','measure','model']).value.mean().to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    if parser.parse_args().smoke:
        smoke()
    else:
        run(Path(os.getenv('E1329_OUT',ROOT/'e1329')))
