"""Independent reconstruction of clocks, two-hour schedules, states, and intervals."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=root/'e1347')
out=parser.parse_args().out
src=np.load(root/'e1287/inputs.npz'); order=src['days'].argsort()
days,q,s,e=[src[k][order] for k in ('days','zone','state','exo')]
daily=pd.read_csv(out/'daily.csv').set_index(['fold','date','arm'])
counts=pd.read_csv(out/'support.csv').set_index(['fold','arm'])
assert len(daily)==135 and daily.index.is_unique and len(counts)==15 and counts.index.is_unique
for f in range(3):
    start=18+9*f
    train=q[1:start-2]; d=np.repeat(np.arange(start,start+9),20); u=np.tile(np.arange(7,84,4),9)
    z=np.load(out/f'fold{f}.npz'); prev=np.load(root/f'e1346/fold{f}.npz')
    air,p=z['air'],z['paths']; old=prev['air']
    np.testing.assert_equal(days[d],z['dates']); np.testing.assert_equal(u,z['u'])
    np.testing.assert_equal(days[1:start-2],z['train'])
    profile=np.array([sum(day[t] for day in train)/len(train) for t in range(q.shape[1])])
    np.testing.assert_allclose(profile,z['profile'],rtol=0,atol=1e-9)
    np.testing.assert_equal(air[[2,4]],old[[0,2]])
    np.testing.assert_equal(p[[2,4]],prev['paths'][[0,2]])
    numer=np.zeros(2)
    denom=0.
    for day,obs in enumerate(train):
        other=np.delete(train,day,axis=0).mean(0)
        for t in range(7,84,4):
            x=obs[t]-other[t]
            denom+=x@x
            for h,k in enumerate((t,t+4)):
                numer[h]+=x@(obs[k+1:k+5].mean(0)-other[k])
    beta=np.clip(numer/denom,0,1) if denom else np.zeros(2)
    np.testing.assert_allclose(beta,z['beta'],atol=1e-12)
    bank,upper=joblib.load(root/f'e1322/models{f}.joblib')
    for a,name in enumerate(('F','R','Z','H','L')):
        st,last=s[d,u+1],q[d,u]
        for h in range(8):
            t=u+4*(h//4)
            target=q[d,u]
            if name=='L':
                target=q[d,u+h+1]
            elif name!='H':
                weight={'F':beta[h//4],'Z':0,'R':1}[name]
                target=(profile[t]+weight*(q[d,u]-profile[u])).clip(min=0)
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
            vals=[schedule.sum()/80,schedule[:,:4].sum()/80,schedule[:,4:].sum()/80,
                  path[:,-1,0].mean(),nh.sum()*.75,do.sum()*.75,nh[:,4:].sum()*.75,do[:,4:].sum()*.75]
            hourly=lambda a: np.stack((a[:,:4].mean(1),a[:,4:].mean(1)),axis=1)
            vals.append(np.abs(hourly(schedule)-hourly(old[2,take])).mean())
            np.testing.assert_allclose(daily.loc[f,days[day],name],vals,atol=1e-9)
table=pd.read_csv(out/'intervals.csv')
assert len(table)==54 and not table.duplicated(['metric','contrast']).any()
starts=np.random.default_rng(0).integers(9,size=(3000,3,3))
for row in table.itertuples():
    g=daily[row.metric].unstack('arm').sort_index()
    a,b=row.contrast.split('-'); diff=g[a]-g[b]
    v=diff.values.reshape(3,9)
    sample=sum(v[f,(starts[:,f]+j)%9].sum(1) for f in range(3) for j in range(3))/27
    np.testing.assert_allclose([row.mean,row.lo,row.hi],[v.mean(),*np.quantile(sample,[.025,.975])],atol=1e-9)
print('Verified 540 pairs, training slopes, all five schedules and paths, 135 daily cells, 54 intervals.')
