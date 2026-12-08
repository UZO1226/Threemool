"""Independent reconstruction of clocks, two-hour schedules, states, and intervals."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=root/'e1349')
out=parser.parse_args().out
src=np.load(root/'e1287/inputs.npz'); order=src['days'].argsort()
days,q,s,e=[src[k][order] for k in ('days','zone','state','exo')]
daily=pd.read_csv(out/'daily.csv').set_index(['fold','date','arm'])
counts=pd.read_csv(out/'support.csv').set_index(['fold','arm'])
assert len(daily)==108 and daily.index.is_unique and len(counts)==12 and counts.index.is_unique
for f in range(3):
    start=18+9*f
    train=q[1:start-2]; d=np.repeat(np.arange(start,start+9),20); u=np.tile(np.arange(7,84,4),9)
    z=np.load(out/f'fold{f}.npz'); prev=np.load(root/f'e1348/fold{f}.npz')
    air,p=z['air'],z['paths']; old=prev['air']
    np.testing.assert_equal(days[d],z['dates']); np.testing.assert_equal(u,z['u'])
    np.testing.assert_equal(days[1:start-2],z['train'])
    np.testing.assert_equal(air[0],old[3])
    np.testing.assert_equal(p[0],prev['paths'][3])
    names=('L','P','H','R')
    np.testing.assert_equal(z['arms'],names)
    perms=((0,1,2,3),(1,0,3,2),(2,3,0,1),(3,2,1,0))
    for k in (0,4):
        for arm in air:
            np.testing.assert_allclose(arm[:,k:k+4].sum(1),old[3,:,k:k+4].sum(1))
    for k in range(0,8,2):
        np.testing.assert_allclose(air[1,:,k:k+2].sum(1),air[0,:,k:k+2].sum(1))
    bank,upper=joblib.load(root/f'e1322/models{f}.joblib')
    for a,name in enumerate(names):
        st,last=s[d,u+1],q[d,u]
        for h in range(8):
            target=q[d,u+1+4*(h//4)+perms[a][h%4]]
            np.testing.assert_allclose(air[a,:,h],target,rtol=0,atol=1e-9)
            x=np.column_stack((st,e[d,u+1+h],air[a,:,h]/1000,last/1000))
            st=np.clip(st+np.stack([reg.predict(x) for reg in bank[1]],1),0,upper)
            np.testing.assert_equal(st,p[a,:,h]); last=air[a,:,h]
        outliers=((air[a]<train.min((0,1))-1e-10)|(air[a]>train.max((0,1))+1e-10)).any(-1)
        np.testing.assert_equal(counts.loc[f,name].values,[180,outliers[:,:4].any(1).sum(),
                                outliers[:,4:].any(1).sum(),outliers.any(1).sum()])
        for day in set(d):
            take=d==day; path=p[a,take]; schedule=air[a,take]
            obs=np.stack([s[day,u[take]+2+h] for h in range(8)],axis=1)
            n,truth=path[...,0],obs[...,0]
            oxygen=np.maximum.reduce([path[...,j] for j in (2,3,4)])
            measured=np.maximum.reduce([obs[...,j] for j in (2,3,4)])
            vals=[abs(n-truth).mean(),abs(oxygen-measured).mean(),
                  abs(n[:,-1]-truth[:,-1]).mean(),abs(oxygen[:,-1]-measured[:,-1]).mean(),
                  ((n>4)!=(truth>4)).sum()*.75,((oxygen>2)!=(measured>2)).sum()*.75,
                  abs(n-p[0,take,:,0]).mean(),abs(oxygen-p[0,take,:,2:].max(-1)).mean()]
            np.testing.assert_allclose(daily.loc[f,days[day],name],vals,atol=1e-9)
table=pd.read_csv(out/'intervals.csv')
assert len(table)==32 and not table.duplicated(['metric','contrast']).any()
starts=np.random.default_rng(0).integers(9,size=(3000,3,3))
for row in table.itertuples():
    g=daily[row.metric].unstack('arm').sort_index()
    if row.contrast=='interaction':
        diff=(g.R-g.H)-(g.P-g.L)
    else:
        a,b=row.contrast.split('-'); diff=g[a]-g[b]
    v=diff.values.reshape(3,9)
    sample=sum(v[f,(starts[:,f]+j)%9].sum(1) for f in range(3) for j in range(3))/27
    np.testing.assert_allclose([row.mean,row.lo,row.hi],[v.mean(),*np.quantile(sample,[.025,.975])],atol=1e-9)
print('Verified all four permutations, volume, observed targets, eight-step paths, 108 daily cells and 32 intervals.')
