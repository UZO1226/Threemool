"""Verify frozen predictions against the released CSV and a separate LAD solver."""
import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor

root=Path('/home/jio/fcsrl_src/results')
parser=argparse.ArgumentParser()
parser.add_argument('--out', type=Path, default=root/'e1367')
out=parser.parse_args().out
source=Path('/home/jio/사물/Yoo/data/dynamic-modeling-of-wastewater-treatment-process/train_val_test_online_dataset.csv')
archives=[np.load(out/f'fold{f}.npz') for f in range(3)]
refs=[np.load(root/f'e1366/fold{f}.npz') for f in range(3)]
wanted={d for ref in refs for d in ref['dates']}
by_date={d:[] for d in wanted}
with source.open() as stream:
    for row in csv.DictReader(stream,delimiter='\t'):
        date=row['DATETIME'][:10]
        if date>max(wanted):
            break
        if date in wanted:
            by_date[date].append((datetime.fromisoformat(row['DATETIME']),float(row['DO_3']),
                                  [float(row[f'Q_air_{j}']) for j in range(1,6)]))
daily=pd.read_csv(out/'daily.csv').set_index(['fold','date'])
report=pd.read_csv(out/'intervals.csv').set_index('measure')
strata=pd.read_csv(out/'strata.csv').set_index('group')
methods=['C','L','D','P','LL']
assert len(daily)==27 and len(report)==11 and len(strata)==3
errors=[]; sizes=[]
for f,(z,ref) in enumerate(zip(archives,refs)):
    np.testing.assert_equal(z['dates'],ref['dates'])
    np.testing.assert_equal(z['t'],np.arange(8,92))
    xs=[];ys=[]
    for j,date in enumerate(ref['dates']):
        day=by_date[date]
        assert len(day)==96 and all(b[0]-a[0]==timedelta(minutes=15) for a,b in zip(day,day[1:]))
        s=np.array([v[1] for v in day]); q=np.array([v[2] for v in day])
        x=np.array([[q[t,4]-q[t-1,4],q[t-1,4]-q[t-2,4],s[t]-s[t-1]] for t in range(8,92)])
        p=s[8:92]; y=s[9:93]
        np.testing.assert_allclose(x.T,z['features'][:,j],atol=1e-10,rtol=0)
        np.testing.assert_allclose(y,z['truth'][j],atol=1e-12,rtol=0)
        if j<2:
            xs.extend(x);ys.extend(y-p)
            if j==1:
                co=[]
                for v,stored in zip(np.transpose(xs),z['coeff']):
                    lad=QuantileRegressor(quantile=.5,alpha=0,fit_intercept=False).fit(v[:,None],ys)
                    nz=v!=0
                    points=np.unique(np.asarray(ys)[nz]/v[nz]) if nz.any() else np.array([0.])
                    loss=abs(np.asarray(ys)[None,:]-points[:,None]*v).sum(1)
                    best=points[np.flatnonzero(np.isclose(loss,loss.min(),rtol=0,atol=1e-12))[0]]
                    np.testing.assert_allclose(stored,best,atol=1e-10)
                    np.testing.assert_allclose(abs(ys-lad.predict(v[:,None])).sum(),loss.min(),atol=1e-9)
                    co.append(best)
            continue
        ll=p+ref['weights'][1,0]*(ref['pair'][1,0,j]-ref['pair'][1,1,j])
        pred=np.column_stack((p[:,None]+x*np.array(co),p,ll))
        np.testing.assert_allclose(z['pred'][:,j-2],pred.T,atol=1e-10,rtol=0)
        err=abs(pred-y[:,None])
        np.testing.assert_allclose(daily.loc[f,date].to_numpy(),err.mean(0),atol=1e-12)
        size=np.abs(q[8:92]-q[7:91]).sum(1)
        np.testing.assert_allclose(size,z['size'][j-2],atol=1e-10)
        errors.append(err);sizes.append(size)
err=np.asarray(errors);sizes=np.asarray(sizes)
draws=np.random.default_rng(0).integers(9,size=(3000,3,3))
ix=np.array([[9*f+(v+k)%9 for f,blocks in enumerate(draw) for v in blocks for k in range(3)] for draw in draws])
for name,row in report.iterrows():
    parts=name.split('-')
    diff=err[:,:,methods.index(parts[0])].copy()
    if len(parts)==2:
        diff-=err[:,:,methods.index(parts[1])]
    values=diff.mean(1)
    np.testing.assert_allclose(row,[values.mean(),*np.percentile(values[ix].mean(1),[2.5,97.5])],atol=1e-12)
low,high=np.percentile(sizes,[50,90])
for name,mask in [('lower50',sizes<low),('middle40',(sizes>=low)&(sizes<high)),('upper10',sizes>=high)]:
    row=strata.loc[name]
    assert row.n==mask.sum()
    np.testing.assert_allclose(row[methods],err[mask].mean(0),atol=1e-12)
print('Verified released CSV alignment, nine slopes, frozen LL, all point predictions, 27 daily rows, 11 intervals and three flow strata.')
