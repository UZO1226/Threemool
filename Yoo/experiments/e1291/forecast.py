"""Evaluate incremental forecast information in completed zone flow measurements."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

ROOT = Path('/home/jio/fcsrl_src/results')
OUT = Path(os.getenv('E1291_OUT', ROOT / 'e1291'))
ARMS = ('base', 'zone', 'previous_day', 'persistence', 'slope')
TARGETS = ('nh4', 'max_do')


def features(state, flow):
    vol = flow.sum(-1)
    assert np.all(vol > 0)
    frac = flow[..., 1:] / vol[..., None]
    t = np.arange(2, 95)
    phase = 2*np.pi*t / 96
    clock = np.broadcast_to(np.stack((np.sin(phase),np.cos(phase)), -1),
                            (len(state),len(t),2))
    base = np.concatenate([state[:,t],state[:,t]-state[:,t-1],
                           np.log1p(vol[:,t-1,None]),np.log1p(vol[:,t-2,None]),
                           frac[:,t-2],clock],axis=-1)
    update = frac[:,t-1]-frac[:,t-2]
    prev = np.full_like(update,np.nan)
    prev[1:] = update[:-1]
    targets = np.stack((state[...,0],state[...,2:].max(-1)),axis=-1)
    arrays = [base,np.concatenate((base,update),axis=-1),np.concatenate((base,prev),axis=-1)]
    return arrays,targets[:,t],targets[:,t+1],targets[:,t]-targets[:,t-1]


def smoke():
    rng = np.random.default_rng(1)
    water = rng.normal(size=(3,96,5))
    flow = rng.uniform(1,10,size=water.shape)
    x,now,future,trend = features(water,flow)
    np.testing.assert_array_equal(x[2][1:,:,-4:],x[1][:-1,:,-4:])
    np.testing.assert_array_equal(future[1,:,0],water[1,3:,0])
    np.testing.assert_array_equal(now[0,:,1],water[0,2:95,2:].max(-1))
    alter = flow.copy()
    alter[:,28:] *= np.array([2,1,4,1,3])
    changed = features(water,alter)[0]
    for a,b in zip(x,changed):
        np.testing.assert_array_equal(a[:,:27],b[:,:27])


def flat(x):
    return x.reshape(-1,x.shape[-1])


def run():
    with np.load(ROOT/'e1287/inputs.npz') as z:
        order = np.argsort(z['days'])
        days = z['days'][order]
        xs,now,actual,slope = features(z['state'][order],z['zone'][order])
    assert len(np.unique(days)) == len(days) == 45
    pred = np.full((5,45,93,2),np.nan)
    splits = []
    foldid = np.full(45,-1)
    for k,(train,test) in enumerate(TimeSeriesSplit(n_splits=3,test_size=9,gap=2).split(days)):
        train = train[train>0]
        assert max(train)+3 == min(test)
        foldid[test] = k
        splits.append((k,len(train),days[train[0]],days[train[-1]],days[test[0]],days[test[-1]]))
        for j,x in enumerate(xs):
            scaler = StandardScaler().fit(flat(x[train]))
            model = Ridge(alpha=1,solver='svd').fit(scaler.transform(flat(x[train])),flat((actual-now)[train]))
            delta = model.predict(scaler.transform(flat(x[test]))).reshape(len(test),93,2)
            pred[j,test] = now[test]+delta
        pred[3,test] = now[test]
        pred[4,test] = now[test]+slope[test]
    test = np.flatnonzero(foldid>=0)
    pred = pred[:,test]
    assert np.isfinite(pred).all() and len(test)==27
    mae = np.abs(pred-actual[test]).mean(2)
    rng = np.random.default_rng(0)
    starts = rng.integers(0,9,size=(3000,3,3))
    idx = (np.arange(3)*9)[None,:,None,None] + (starts[...,None]+np.arange(3))%9
    resamples = idx.reshape(3000,27)
    daily = [(days[i],foldid[i],arm,*err) for arm,errors in zip(ARMS,mae)
             for i,err in zip(test,errors)]
    contrasts = []
    for j in (0,2):
        delta = mae[1]-mae[j]
        intervals = np.quantile(delta[resamples].mean(1),[.025,.975],axis=0)
        for t,target in enumerate(TARGETS):
            contrasts.append((target,ARMS[j],mae[1,:,t].mean(),mae[j,:,t].mean(),delta[:,t].mean(),
                              *intervals[:,t],sum(delta[:,t]<0),intervals[1,t]<0))
    OUT.mkdir(exist_ok=True)
    with (OUT/'predictions.npz').open('xb') as f:
        np.savez_compressed(f,days=days[test],fold=foldid[test],arms=ARMS,pred=pred,actual=actual[test])
    for name,rows,cols in [('daily',daily,'day fold arm nh4 max_do'),
                           ('splits',splits,'fold train_days train_start train_end test_start test_end'),
                           ('contrasts',contrasts,'target reference zone_mae ref_mae delta lo hi days_lower passed')]:
        table = pd.DataFrame(rows,columns=cols.split())
        table.to_csv(OUT/(name+'.csv'),mode='x',index=False)
        if name!='daily': print(table.round(6).to_string(index=False))
    print('mean MAE by arm',dict(zip(ARMS,mae.mean(1).round(6).tolist())))
    dates = days.astype('datetime64[D]')
    print('evaluation days with immediately previous calendar day',sum((dates[test]-dates[test-1]).astype(int)==1))


if __name__=='__main__':
    smoke()
    if sys.argv[1:] != ['smoke']:
        run()
