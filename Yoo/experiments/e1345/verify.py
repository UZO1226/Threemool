"""Rebuild profiles, schedule decisions and transitions from fixed historical inputs."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=root/'e1345')
out=parser.parse_args().out
src=np.load(root/'e1287/inputs.npz'); order=src['days'].argsort()
days,q,e=[src[k][order] for k in ('days','zone','exo')]
daily=pd.read_csv(out/'daily.csv').set_index(['fold','date','arm'])
support=pd.read_csv(out/'support.csv').set_index(['fold','arm'])
assert len(daily)==162 and daily.index.is_unique and len(support)==18 and support.index.is_unique
for f in range(3):
    prev=np.load(root/f'e1343/fold{f}.npz')
    first=np.load(root/f'e1342/fold{f}.npz')['paths'][:,3,:,:4]
    saved=np.load(out/f'fold{f}.npz')
    air,p=saved['air'],saved['second']; old=prev['air']; target=prev['targets'][3]
    start=18+9*f
    train=q[1:start-2]
    d=np.repeat(np.arange(start,start+9),20); u=np.tile(np.arange(7,84,4),9)
    np.testing.assert_equal(saved['train'],days[1:start-2])
    np.testing.assert_equal(saved['dates'],days[d]); np.testing.assert_equal(saved['u'],u)
    profile=np.array([sum(day[t].sum() for day in train)/len(train) for t in range(q.shape[1])])
    np.testing.assert_allclose(profile,saved['profile'],atol=1e-9,rtol=0)
    np.testing.assert_equal(air[[0,5]],old[[3,4]])
    np.testing.assert_equal(p[[0,5]],prev['second'][[3,4]])
    model,upper=joblib.load(root/f'e1322/models{f}.joblib')
    for a,arm in enumerate(('B','P','D','S','G','L')):
        branch=int(arm=='L')
        np.testing.assert_equal(air[a,:,:4],old[3+branch,:,:4])
        if arm not in ('B','L'):
            for i,t in enumerate(u+4):
                own=old[3,i,3]; total=own.sum()
                offset,cap=profile[t-1],profile[t]
                if arm=='D':
                    offset=profile[10:87:4].mean()
                    cap=profile[11:88:4].mean()
                quantity=max(0,offset+target[i]-total)
                if first[0,i,2,0]<=4:
                    quantity=min(quantity,cap)
                    if arm=='G': quantity=min(quantity,total)
                if arm=='S': quantity=cap
                shares=own/total if total>0 else np.full(5,.2)
                np.testing.assert_allclose(air[a,i,4:],np.tile(quantity*shares,(4,1)),atol=1e-8,rtol=0)
        for h in range(4):
            current=first[branch,:,3] if h==0 else p[a,:,h-1]
            x=np.column_stack((current,e[d,u+5+h],air[a,:,4+h]/1000,air[a,:,3+h]/1000))
            expected=np.clip(current+np.stack([reg.predict(x) for reg in model[1]],1),0,upper)
            np.testing.assert_equal(p[a,:,h],expected)
        lower=train.min((0,1)); higher=train.max((0,1))
        outside=((air[a,:,4:]<lower)|(air[a,:,4:]>higher)).any((1,2))
        increases=(air[a,:,4].sum(1)-air[a,:,3].sum(1)>1e-8)&(first[branch,:,2,0]<=4)
        np.testing.assert_equal(support.loc[f,arm].values,[180,outside.sum(),increases.sum()])
        for day in set(d):
            take=d==day; path=p[a,take]
            expected=[air[a,take].sum()/80,path[:,-1,0].mean(),(path[...,0]>4).sum()*15/20,
                      (path[...,2:]>2).any(-1).sum()*15/20]
            np.testing.assert_allclose(daily.loc[f,days[day],arm],expected,atol=1e-9)
intervals=pd.read_csv(out/'intervals.csv')
assert len(intervals)==24 and not intervals.duplicated(['metric','arm','base']).any()
starts=np.random.default_rng(0).integers(9,size=(3000,3,3))
for r in intervals.itertuples():
    frame=daily[r.metric].unstack('arm').sort_index()
    x=(frame[r.arm]-frame[r.base]).values.reshape(3,9)
    draws=sum(x[i,(starts[:,i]+j)%9].sum(1) for i in range(3) for j in range(3))/27
    np.testing.assert_allclose([x.mean(),*np.quantile(draws,[.025,.975])],[r.mean,r.lo,r.hi],atol=1e-9)
print('Verified all training clocks, six arms on 540 pairs, four transitions, logged and self-reference endpoints, 162 daily rows and 24 intervals.')
