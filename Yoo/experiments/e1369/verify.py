"""Rebuild the local tree and both calibration slopes before checking the masks."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

base=Path('/home/jio/fcsrl_src/results')
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=base/'e1369')
out=parser.parse_args().out
from sklearn.ensemble import HistGradientBoostingRegressor
import csv

dates = sorted(np.load(base/'e1260/locked.npz')['days'])[23:68]
assert set(dates).isdisjoint(np.load(base/'e1287/inputs.npz')['days'])
table = pd.read_pickle(base/'e139/main/prefix148/prepared/data.pkl')['data']
records = [table.loc[day] for day in dates]
online = Path('/home/jio/사물/Yoo/data/dynamic-modeling-of-wastewater-treatment-process/train_val_test_online_dataset.csv')
observed = []
with online.open() as stream:
    for row in csv.DictReader(stream,delimiter='\t'):
        day = row['DATETIME'][:10]
        if day > dates[-1]:
            break
        if day in dates:
            observed.append((row['DATETIME'],float(row['DO_3']),float(row['Q_air_5'])))
aligned = pd.concat(records)
assert aligned.index.equals(pd.DatetimeIndex([row[0] for row in observed]))
np.testing.assert_allclose(aligned[['do3','air5']], [row[1:] for row in observed],rtol=1e-14,atol=1e-13)
dates=np.asarray(dates)
s,e,q = (np.stack([rec[names.split()].to_numpy(float) for rec in records]) for names in
         ('nh4 no3 do1 do2 do3','q_in temp sin cos inf_s_nh inf_s_nd inf_x_nd inf_s_s inf_x_s',
          'air1 air2 air3 air4 air5'))
daily=pd.read_csv(out/'daily.csv').set_index(['fold','date'])
activity=pd.read_csv(out/'activity.csv').set_index('fold')
report=pd.read_csv(out/'intervals.csv').set_index('measure')
methods=['P','C','G','J','LL']
assert len(daily)==27 and len(activity)==3 and len(report)==12
all_errors=[]
for f in range(3):
    z=np.load(out/f'fold{f}.npz')
    train=np.arange(1,16+9*f)
    np.testing.assert_equal(dates[train],z['train'])
    np.testing.assert_equal(z['t'],np.arange(8,92))
    rows=[]
    change=[]
    for d in train:
        air=q[d,:,4]/1000
        rows.append(np.c_[s[d,:95],e[d,:95],air[:95],np.r_[air[0],air[:94]]])
        change.extend(s[d,1:,4]-s[d,:95,4])
    tree=HistGradientBoostingRegressor(max_iter=100,learning_rate=.08,max_leaf_nodes=15,
        min_samples_leaf=20,random_state=0,early_stopping=False,monotonic_cst=[0]*14+[1,1])
    tree.fit(np.vstack(rows),change)
    stored=joblib.load(out/f'model{f}.joblib')
    np.testing.assert_equal(stored.predict(np.vstack(rows)),tree.predict(np.vstack(rows)))
    cap=np.maximum(1.,1.2*s[train].max(axis=(0,1)))
    np.testing.assert_equal(cap[4],z['cap'])
    subset=np.arange(16+9*f,27+9*f)
    np.testing.assert_equal(dates[subset],z['dates'])
    p=s[subset,8:92,4]; truth=s[subset,9:93,4]
    flow=q[subset,8:92,4]-q[subset,7:91,4]
    increments=[]
    for jday,d in enumerate(subset):
        def estimate(t,cmd):
            inputs=np.c_[s[d,t],e[d,t],cmd/1000,q[d,t-1,4]/1000]
            return s[d,t,4]+tree.predict(inputs)
        h=np.arange(4,91)
        residual=s[d,h+1,4]-np.clip(estimate(h,q[d,h,4]),0,cap[4])
        bias=np.array([np.mean(residual[k:k+4]) for k in range(84)])
        t=np.arange(8,92)
        a,b=(np.clip(estimate(t,cmd)+bias,0,cap[4]) for cmd in (q[d,t,4],q[d,t-1,4]))
        np.testing.assert_array_equal(z["pair"][:,jday],np.stack((a,b)))
        increments.append(a-b)
    increments=np.asarray(increments)
    co=[]
    for j,x in enumerate((flow[:2],increments[:2])):
        y=(truth-p)[:2]
        nz=x!=0
        points=y[nz]/x[nz] if nz.any() else np.array([0.])
        if j==1:
            points=np.clip(np.r_[0,1,points],0,1)
        points=np.unique(points)
        loss=np.abs(y.ravel()[None,:]-points[:,None]*x.ravel()).sum(1)
        co.append(points[loss.argmin()])
    np.testing.assert_allclose(co,[z["beta"],z["alpha"]],rtol=0,atol=1e-14)
    np.testing.assert_equal(z["flow"],flow)
    ll=p+co[1]*increments
    c=p+co[0]*flow
    active=ll!=p
    u=np.abs(flow[:2].ravel())
    target=np.count_nonzero(active[:2])
    if target in (0,u.size):
        cut=np.inf if target==0 else -np.inf
    else:
        cuts=np.r_[-np.inf,np.unique(u)]
        cut=min(cuts,key=lambda value:(abs(np.count_nonzero(u>value)-target),np.count_nonzero(u>value)))
    g=np.abs(flow)>cut
    np.testing.assert_equal(z['cut'],cut)
    np.testing.assert_equal(z['target_count'],target)
    np.testing.assert_equal(z['large'],g)
    np.testing.assert_equal(z['changed'],active)
    cg,ca=g[2:],active[2:]
    np.testing.assert_allclose(activity.loc[f],[cut,target,g[:2].sum(),cg.sum(),ca.sum(),(cg&ca).sum(),(cg|ca).sum()],atol=1e-12)
    pred=np.array([p,c,np.where(g,c,p),np.where(active,c,p),ll])[:,2:]
    np.testing.assert_allclose(pred,z['pred'],atol=1e-12,rtol=0)
    np.testing.assert_equal(z['truth'],truth[2:])
    errors=np.abs(pred-truth[2:])
    for j,d in enumerate(subset[2:]):
        np.testing.assert_allclose(daily.loc[f,dates[d]],errors[:,j].mean(1),atol=1e-12)
    all_errors.append(errors)
errors=np.concatenate(all_errors,axis=1)
starts=np.random.default_rng(0).integers(9,size=(3000,3,3))
ix=np.array([[9*f+(v+k)%9 for f,blocks in enumerate(draw) for v in blocks for k in range(3)] for draw in starts])
for name,row in report.iterrows():
    names=name.split('-')
    values=errors[methods.index(names[0])].copy()
    if len(names)>1:
        values-=errors[methods.index(names[1])]
    day=values.mean(1)
    np.testing.assert_allclose(row,[day.mean(),*np.percentile(day[ix].mean(1),[2.5,97.5])],atol=1e-12)
print('Verified 4320 raw DO3/airflow records, 3 independent tree refits, 3 thresholds, 6 slopes, per-origin masks and predictions, 27 days, activity counts and 12 intervals.')
