"""Rebuild commands using a separately fit scalar ridge and check all transitions."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=root/'e1343')
out=parser.parse_args().out
raw=np.load(root/'e1287/inputs.npz')
order=raw['days'].argsort()
days,q,s,e=[raw[k][order] for k in ('days','zone','state','exo')]
daily=pd.read_csv(out/'daily.csv').set_index(['fold','date','arm'])
counts=pd.read_csv(out/'decisions.csv').set_index(['fold','arm'])
assert len(daily)==135 and daily.index.is_unique and len(counts)==12 and counts.index.is_unique


def make_row(flow,weather,prev,now):
    cols=[0,2,3,4]
    return [*flow[:-1].flatten(),*weather,flow[-1].sum()-flow[-2].sum(),
            *now[cols],*(now[cols]-prev[cols])]


for f in range(3):
    first=18+9*f
    train=range(1,first-2)
    x=[]; y=[]
    for d in train:
        for u in range(7,92):
            x.append(make_row(q[d,u-4:u+1],e[d,u-1],s[d,u-1],s[d,u]))
            y.append(q[d,u+1:u+5].sum()/4-q[d,u-1].sum())
    x=np.asarray(x); y=np.asarray(y)
    mu=x.mean(0); sd=x.std(0); sd[np.ptp(x,axis=0)==0]=1
    xx=(x-mu)/sd; center=xx.mean(0); xx-=center
    coef=np.linalg.solve(xx.T@xx+np.eye(38),xx.T@(y-y.mean()))
    saved=np.load(out/f'fold{f}.npz'); prev=np.load(root/f'e1342/fold{f}.npz')
    frozen=np.load(root/f'e1332/fold{f}.npz')
    air=saved['air']; p=saved['second']
    d=np.repeat(np.arange(first,first+9),20); u=np.tile(np.arange(7,84,4),9)
    np.testing.assert_equal(saved['u'],u); np.testing.assert_equal(saved['dates'],days[d])
    np.testing.assert_equal(prev['u'],u); np.testing.assert_equal(prev['dates'],days[d])
    np.testing.assert_equal(air[[0,4]],prev['air'])
    np.testing.assert_equal(p[[0,4]],prev['paths'][:,3,:,4:])
    bank,upper=joblib.load(root/f'e1322/models{f}.joblib')
    for a,arm in enumerate(('K','T','Q','B','L')):
        branch=int(a==4)
        initial=prev['paths'][branch,3,:,3]
        np.testing.assert_equal(air[a,:,:4],prev['air'][branch,:,:4])
        if a<4:
            admit=0
            for i,(day,start) in enumerate(zip(d,u)):
                v=start+4
                water=prev['paths'][0,3,i,:4]
                h=q[day,start:v+1].copy()
                if a>=2: h[1:]=air[a,i,:4]
                old,now=(water[1],water[2]) if a==3 else (s[day,v-1],s[day,v])
                row=make_row(h,e[day,v-1],old,now)
                delta=((row-mu)/sd-center)@coef+y.mean()
                if a==0:
                    mask=(frozen['days']==days[day])&(frozen['u']==v)
                    np.testing.assert_allclose(delta,frozen['known_fresh'][mask,0],atol=1e-8,rtol=0)
                target=delta+h[-2].sum()
                np.testing.assert_allclose(target,saved['targets'][a,i],atol=1e-8,rtol=0)
                nh=s[day,v,0] if a==0 else water[2,0]
                base=h[-1]; total=base.sum()
                admit+=int(target>total and nh>4)
                chosen=base if target>=total and nh<=4 else max(target,0)*(base/total if total else np.full(5,.2))
                np.testing.assert_allclose(air[a,i,4:],np.tile(chosen,(4,1)),atol=1e-8,rtol=0)
            low=q[1:first-2].min((0,1)); high=q[1:first-2].max((0,1))
            cmd=air[a,:,4]
            expected=[180,((abs(cmd-air[0,:,4])>1e-8).any(1)).sum(),admit,((cmd<low)|(cmd>high)).any(1).sum()]
            np.testing.assert_equal(counts.loc[f,arm].values,expected)
        st=initial; last=air[a,:,3]
        for j in range(4):
            cmd=air[a,:,4+j]; x=np.column_stack((st,e[d,u+5+j],cmd/1000,last/1000))
            st=np.clip(st+np.stack([reg.predict(x) for reg in bank[1]],axis=1),0,upper)
            np.testing.assert_equal(st,p[a,:,j]); last=cmd
        for day in set(d):
            take=d==day; block=p[a,take]
            expected=[air[a,take].sum()/80,block[:,-1,0].mean(),
                      (block[...,0]>4).sum()*15/20,(block[...,2:]>2).any(-1).sum()*15/20]
            np.testing.assert_allclose(daily.loc[f,days[day],arm].values,expected,atol=1e-9)
table=pd.read_csv(out/'intervals.csv')
assert len(table)==20 and not table.duplicated(['arm','base','metric']).any()
starts=np.random.default_rng(0).integers(9,size=(3000,3,3))
for row in table.itertuples():
    v=daily[row.metric].unstack('arm').sort_index()
    effect=(v[row.arm]-v[row.base]).to_numpy().reshape(3,9)
    sample=sum(effect[i,(starts[:,i]+j)%9].sum(1) for i in range(3) for j in range(3))/27
    np.testing.assert_allclose([row.mean,row.lo,row.hi],[effect.mean(),*np.quantile(sample,[.025,.975])],atol=1e-9)
print('Verified 540 pairs, historical forecast reproduction, 2160 recalculated plans, five paths, 135 day rows and 20 intervals.')
print(counts.groupby('arm').sum())
