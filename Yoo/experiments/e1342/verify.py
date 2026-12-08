"""Verify boundary histories against archived windows, inputs and an independent recursion."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
parser = argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=root/'e1342')
out = parser.parse_args().out
daily = pd.read_csv(out/'daily.csv').set_index(['fold','date','arm','mode'])
assert daily.index.is_unique and len(daily)==216
with np.load(root/'e1287/inputs.npz') as src:
    o = np.argsort(src['days'])
    days, states, flow, exo = [src[k][o] for k in ('days','state','zone','exo')]
for f in range(3):
    z = np.load(out/f'fold{f}.npz')
    old = np.load(root/f'e1341/fold{f}.npz')
    maps = np.array([i for i,t in enumerate(old['u']) if t != 87])
    d = np.repeat(np.arange(18+9*f,27+9*f),20)
    u = np.tile(np.arange(7,84,4),9)
    np.testing.assert_equal(z['dates'],days[d])
    np.testing.assert_equal(z['u'],u)
    np.testing.assert_equal(z['observed'],states[d,u+9])
    bank,upper = joblib.load(root/f'e1322/models{f}.joblib')
    for a,(label,old_a) in enumerate((('gate',3),('logged',5))):
        schedule = z['air'][a]
        for h in range(8):
            np.testing.assert_equal(schedule[:,h],old['air'][old_a,maps+h//4,h%4])
            if a: np.testing.assert_equal(schedule[:,h],flow[d,u+1+h])
        for b,mode in enumerate(('R','S','A','F')):
            path = z['paths'][a,b]
            np.testing.assert_equal(path[:,:4],old['paths'][old_a,0,maps])
            if b==0:
                np.testing.assert_equal(path[:,4:],old['paths'][old_a,0,maps+1])
            s,prev = states[d,u+1],flow[d,u]
            for h in range(8):
                if h==4:
                    if mode in ('R','A'): s=states[d,u+5]
                    if mode in ('R','S'): prev=flow[d,u+4]
                x=np.column_stack((s,exo[d,u+h+1],schedule[:,h]/1000,prev/1000))
                s=np.clip(s+np.stack([m.predict(x) for m in bank[1]],1),0,upper)
                np.testing.assert_equal(s,path[:,h])
                prev=schedule[:,h]
            for day in np.unique(d):
                take=d==day
                p=path[take,4:]; last=p[:,-1]; obs=states[d[take],u[take]+9]
                nh=last[:,0]; do=last[:,2:].max(1)
                ne=nh-obs[:,0]; de=do-obs[:,2:].max(1)
                expected=[nh.mean(),do.mean(),(p[...,0]>4).sum()*15/20,
                          (p[...,2:]>2).any(-1).sum()*15/20,schedule[take].sum()/80,
                          ne.mean(),abs(ne).mean(),de.mean(),abs(de).mean()]
                np.testing.assert_allclose(daily.loc[f,days[day],label,mode],expected,atol=1e-9)
    np.testing.assert_equal(z['paths'][1,0],z['paths'][1,2])
    np.testing.assert_equal(z['paths'][1,1],z['paths'][1,3])
table = pd.read_csv(out/'intervals.csv')
assert len(table)==45 and not table.duplicated(['metric','mode']).any()
starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
for row in table.itertuples():
    frame=daily[row.metric].unstack(['arm','mode']).sort_index()
    def contrast(mode):
        l=frame['logged',mode]
        return l if row.metric.endswith(('bias','mae')) else frame['gate',mode]-l
    delta=(contrast('F')-contrast('R') if row.mode=='F-R' else contrast(row.mode)).values.reshape(3,9)
    sample=sum(delta[f,(starts[:,f]+h)%9].sum(1) for f in range(3) for h in range(3))/27
    np.testing.assert_allclose([delta.mean(),*np.quantile(sample,[.025,.975])],
                               [row.mean,row.lo,row.hi],atol=1e-9)
print('Verified 540 within-day pairs, 8 state paths per pair, archived hourly replay, 216 daily rows and 45 intervals.')
