"""Independently reconstruct history-only corrections and date-block comparisons."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=root/'e1350')
out=parser.parse_args().out
raw=np.load(root/'e1287/inputs.npz')
order=raw['days'].argsort()
days,s,q,e=[raw[k][order] for k in ('days','state','zone','exo')]
daily=pd.read_csv(out/'daily.csv').set_index(['fold','date','arm'])
assert len(daily)==189 and daily.index.is_unique
for f in range(3):
    z=np.load(out/f'fold{f}.npz')
    old=np.load(root/f'e1347/fold{f}.npz')
    starts=np.arange(7,84,4)
    test=np.arange(18+9*f,27+9*f)
    history=np.arange(test.min()-2,test.max())
    np.testing.assert_equal(z['dates'],days[test])
    np.testing.assert_equal(z['history'],days[history])
    np.testing.assert_equal(z['u'],starts)
    bank,upper=joblib.load(root/f'e1322/models{f}.joblib')
    errors={}
    for j,d in enumerate(history):
        st=s[d,starts+1]; prev=q[d,starts]; values=[]
        for h in range(8):
            t=starts+1+h
            inp=np.column_stack((st,e[d,t],q[d,t]/1000,prev/1000))
            st=np.clip(st+np.stack([m.predict(inp) for m in bank[1]],1),0,upper)
            np.testing.assert_equal(z['hist_pred'][j,:,h],st[:,4])
            values.append(s[d,t+1,4]-st[:,4]);prev=q[d,t]
        errors[d]=np.column_stack(values)
    for j,d in enumerate(test):
        np.testing.assert_equal(z['calibration'][j],days[[d-2,d-1]])
        assert days[d-2]>max(old['train'])
        matched=(errors[d-1]+errors[d-2])/2
        shifts=[np.zeros_like(matched),np.tile(matched.mean(0),(20,1)),matched]
        np.testing.assert_allclose(z['offsets'][j],shifts,atol=1e-12)
        obs=s[d,starts[:,None]+np.arange(2,10),2:]
        target=obs.max(-1)
        preds={'K':np.repeat(s[d,starts+1,2:][:,None],8,axis=1)}
        for i,policy in ((4,'L'),(0,'F')):
            path=old['paths'][i,j*20:j*20+20,:,2:]
            for shift,label in zip(shifts,'NCT'):
                corrected=np.copy(path)
                corrected[:,:,2]=(path[:,:,2]+shift).clip(min=0)
                preds[policy+label]=corrected
        for label,p in preds.items():
            top=np.maximum.reduce([p[...,k] for k in range(3)])
            delta=p[...,2]-obs[...,2]
            estimated=top>2
            row=[abs(top-target).mean(),abs(delta).mean(),delta.mean(),
                 (estimated!=(target>2)).sum()*.75,estimated.sum()*.75]
            np.testing.assert_allclose(daily.loc[f,days[d],label],row,atol=1e-10)
        for arm,i in [('FN',0),('LN',4)]:
            original=old['paths'][i,j*20:j*20+20,:,2:].max(-1)>2
            np.testing.assert_equal(original.sum()*.75,daily.loc[(f,days[d],arm),'exceed_minutes'])
table=pd.read_csv(out/'intervals.csv')
assert len(table)==25 and not table.duplicated(['metric','contrast']).any()
ids=np.random.default_rng(0).integers(9,size=(3000,3,3))
for row in table.itertuples():
    g=daily[row.metric].unstack('arm').sort_index()
    if row.contrast.endswith('_effect'):
        k=row.contrast[0]
        v=g['F'+k]-g['L'+k]-g.FN+g.LN
    else:
        a,b=row.contrast.split('-');v=g[a]-g[b]
    arr=v.values.reshape(3,9)
    boot=sum(arr[f,(ids[:,f]+j)%9].sum(1) for j in range(3) for f in range(3))/27
    np.testing.assert_allclose([row.mean,row.lo,row.hi],[arr.mean(),*np.quantile(boot,[.025,.975])],atol=1e-10)
print('Confirmed calibration predictions, preceding dates, all corrections, 189 daily cells and 25 intervals.')
