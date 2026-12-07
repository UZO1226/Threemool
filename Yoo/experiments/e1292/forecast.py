"""Predict recorded water quality with and without zone identities."""
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit

ROOT = Path('/home/jio/fcsrl_src/results')
OUT = Path(os.getenv('E1292_OUT', ROOT/'e1292'))
ARMS = ('base','named','sorted','persistence','slope')
TARGETS = ('nh4','max_do')
LIMIT = np.array([4.,2.])


def inputs(water, air):
    t = np.arange(4,95)
    volume = air.sum(-1)
    assert np.all(volume>0)
    share = air/volume[...,None]
    history = [water[:,t-lag]-water[:,t-lag-1] for lag in range(4)]
    history.append((np.log1p(volume[:,t-1])-np.log1p(volume[:,t-2]))[...,None])
    base = np.concatenate(history,axis=-1)
    moved = share[:,t-1]-share[:,t-2]
    levels = np.stack((water[...,0],water[...,2:].max(-1)),axis=-1)
    return base,moved,levels[:,t],levels[:,t+1],levels[:,t]-levels[:,t-1]


def smoke():
    rng = np.random.default_rng(8)
    air = rng.uniform(2,10,(2,96,5))
    w = rng.normal(size=air.shape)
    x,a,now,y,_ = inputs(w,air)
    alt = inputs(w+3,air[...,::-1])
    np.testing.assert_allclose(x,alt[0],atol=1e-12)
    np.testing.assert_allclose(np.sort(a),np.sort(alt[1]),atol=1e-12)
    np.testing.assert_allclose(a[...,::-1],alt[1],atol=1e-12)
    np.testing.assert_allclose(y-now,alt[3]-alt[2],atol=1e-12)
    changed = air.copy()
    changed[:,10:] *= np.arange(1,6)
    for left,right in zip((x,a),inputs(w,changed)[:2]):
        np.testing.assert_array_equal(left[:,:7],right[:,:7])
    for v in inputs(np.ones_like(w),np.ones_like(air))[:2]:
        np.testing.assert_array_equal(v,np.zeros_like(v))


def flat(v):
    return v.reshape(-1,v.shape[-1])


def run():
    with np.load(ROOT/'e1287/inputs.npz') as data:
        order = np.argsort(data['days'])
        days = data['days'][order]
        x,moved,now,actual,slope = inputs(data['state'][order],data['zone'][order])
    assert len(np.unique(days))==45
    pred = np.full((5,*actual.shape),np.nan)
    chronological = TimeSeriesSplit(n_splits=3,test_size=9,gap=2)
    for train,test in chronological.split(days):
        train = train[train>0]
        scale = np.maximum(np.sqrt((flat(x[train])**2).mean(0)),1e-8)
        share_scale = max(np.sqrt((moved[train]**2).mean()),1e-8)
        base = x/scale
        for i,extra in enumerate((None,moved,np.sort(moved,axis=-1))):
            design = base if extra is None else np.concatenate((base,extra/share_scale),axis=-1)
            fit = Ridge(alpha=1,fit_intercept=False,solver='svd').fit(flat(design[train]),flat((actual-now)[train]))
            np.testing.assert_array_equal(fit.predict(np.zeros((1,design.shape[-1]))),[[0.,0.]])
            pred[i,test] = now[test]+fit.predict(flat(design[test])).reshape(now[test].shape)
        pred[3,test] = now[test]
        pred[4,test] = now[test]+slope[test]
    pred,days,now,y = pred[:,18:],days[18:],now[18:],actual[18:]
    assert pred.shape == (5,27,91,2) and np.isfinite(pred).all()
    mae = abs(pred-y).mean(2)
    ids = np.random.default_rng(0).integers(0,9,(3000,3,3))
    ids = ((ids[...,None]+np.arange(3))%9+9*np.arange(3)[None,:,None,None]).reshape(3000,27)
    effects,alarms,daily = [],[],[]
    for j,target in enumerate(TARGETS):
        for ref in [2,(4,3)[j],0]:
            delta = mae[1,:,j]-mae[ref,:,j]
            low,high = np.quantile(delta[ids].mean(1),[.025,.975])
            effects.append((target,ARMS[ref],ref!=0,delta.mean(),low,high,high<0))
        for i,arm in enumerate(ARMS):
            for d,day in enumerate(days):
                daily.append((day,d//9,arm,target,mae[i,d,j],(pred[i,d,:,j]-y[d,:,j]).mean()))
            for name,mask in [('all',np.ones_like(now[...,j],dtype=bool)),('currently_below_or_equal',now[...,j]<=LIMIT[j])]:
                truth = y[...,j][mask]>LIMIT[j]
                alarm = pred[i,...,j][mask]>LIMIT[j]
                alarms.append((target,arm,name,mask.sum(),truth.sum(),(truth&alarm).sum(),(~truth&alarm).sum()))
    OUT.mkdir(exist_ok=True)
    with (OUT/'predictions.npz').open('xb') as f:
        np.savez_compressed(f,days=days,arms=ARMS,actual=y,pred=pred,now=now)
    for name,rows,cols in [('contrasts',effects,'target reference primary difference lo hi below_zero'),
                          ('alarms',alarms,'target arm domain n positive tp fp'),
                          ('daily',daily,'day fold arm target mae bias')]:
        df = pd.DataFrame(rows,columns=cols.split())
        df.to_csv(OUT/(name+'.csv'),mode='x',index=False)
        if name=='contrasts': print(df.round(6).to_string(index=False))
    print('MAE in arm order',mae.mean(1).round(6))


if __name__=='__main__':
    smoke()
    if sys.argv[1:]!=['smoke']:
        run()
