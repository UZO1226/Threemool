"""Independent reconstruction of clocks, two-hour schedules, states, and intervals."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=root/'e1348')
out=parser.parse_args().out
src=np.load(root/'e1287/inputs.npz'); order=src['days'].argsort()
days,q,s,e=[src[k][order] for k in ('days','zone','state','exo')]
daily=pd.read_csv(out/'daily.csv').set_index(['fold','date','arm'])
counts=pd.read_csv(out/'support.csv').set_index(['fold','arm'])
assert len(daily)==162 and daily.index.is_unique and len(counts)==18 and counts.index.is_unique
for f in range(3):
    start=18+9*f
    train=q[1:start-2]; d=np.repeat(np.arange(start,start+9),20); u=np.tile(np.arange(7,84,4),9)
    z=np.load(out/f'fold{f}.npz'); prev=np.load(root/f'e1347/fold{f}.npz')
    air,p=z['air'],z['paths']; old=prev['air']
    np.testing.assert_equal(days[d],z['dates']); np.testing.assert_equal(u,z['u'])
    np.testing.assert_equal(days[1:start-2],z['train'])
    np.testing.assert_equal(air[[0,3]],old[[0,4]])
    np.testing.assert_equal(p[[0,3]],prev['paths'][[0,4]])
    names=('F','A','B','L','AF','FA')
    np.testing.assert_equal(z['arms'],names)
    for index in (1,2):
        for k in (0,4):
            np.testing.assert_allclose(air[index,:,k:k+4].sum(1),air[3,:,k:k+4].sum(1))
    bank,upper=joblib.load(root/f'e1322/models{f}.joblib')
    for a,name in enumerate(names):
        st,last=s[d,u+1],q[d,u]
        for h in range(8):
            arm=name[h//4] if len(name)==2 else name
            if arm=='F':
                target=old[0,:,h]
            else:
                width={'B':2,'A':4,'L':1}[arm]
                first=u+1+(h//width)*width
                target=sum(q[d,first+j] for j in range(width))/width
            np.testing.assert_allclose(air[a,:,h],target,rtol=0,atol=1e-9)
            x=np.column_stack((st,e[d,u+1+h],air[a,:,h]/1000,last/1000))
            st=np.clip(st+np.stack([reg.predict(x) for reg in bank[1]],1),0,upper)
            np.testing.assert_equal(st,p[a,:,h]); last=air[a,:,h]
        outliers=((air[a]<train.min((0,1))-1e-10)|(air[a]>train.max((0,1))+1e-10)).any(-1)
        np.testing.assert_equal(counts.loc[f,name].values,[180,outliers[:,:4].any(1).sum(),
                                outliers[:,4:].any(1).sum(),outliers.any(1).sum()])
        for day in set(d):
            take=d==day; path=p[a,take]; schedule=air[a,take]
            nh=path[...,0]>4; do=(path[...,2:]>2).any(-1)
            ref=p[3,take]
            nhdiff=nh.sum(1)-(ref[...,0]>4).sum(1)
            dodiff=do.sum(1)-(ref[...,2:]>2).any(-1).sum(1)
            vals=[schedule.sum()/80,path[:,-1,0].mean(),nh.sum()*.75,do.sum()*.75,
                  abs(path[:,-1,0]-ref[:,-1,0]).mean(),abs(nhdiff).mean()*15,
                  abs(dodiff).mean()*15]
            np.testing.assert_allclose(daily.loc[f,days[day],name],vals,atol=1e-9)
table=pd.read_csv(out/'intervals.csv')
assert len(table)==49 and not table.duplicated(['metric','contrast']).any()
starts=np.random.default_rng(0).integers(9,size=(3000,3,3))
for row in table.itertuples():
    g=daily[row.metric].unstack('arm').sort_index()
    a,b=row.contrast.split('-'); diff=g[a]-g[b]
    v=diff.values.reshape(3,9)
    sample=sum(v[f,(starts[:,f]+j)%9].sum(1) for f in range(3) for j in range(3))/27
    np.testing.assert_allclose([row.mean,row.lo,row.hi],[v.mean(),*np.quantile(sample,[.025,.975])],atol=1e-9)
print('Verified six schedules, hourly air conservation, 540 pairs of eight-step paths, 162 daily cells and 49 intervals.')
