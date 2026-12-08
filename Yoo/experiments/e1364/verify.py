"""Recalculate each command history, calibrated transition, and threshold contrast."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=root/'e1364')
out=parser.parse_args().out
raw=np.load(root/'e1287/inputs.npz')
idx=raw['days'].argsort()
s,e,q,dates=[raw[key][idx] for key in ('state','exo','zone','days')]
daily=pd.read_csv(out/'daily.csv').set_index(['fold','date','mode','target','dose']).sort_index()
mirror=pd.read_csv(out/'mirror.csv').set_index(['fold','date','mode']).sort_index()
assert daily.index.is_unique and mirror.index.is_unique and len(daily)==648 and len(mirror)==54
for f in range(3):
    reg,cap=joblib.load(root/f'e1322/models{f}.joblib')
    local=joblib.load(root/f'e1326/models{f}.joblib')['local']
    pack=np.load(out/f'fold{f}.npz')
    paths=pack['paths']
    np.testing.assert_equal(pack['grid'],np.arange(98,103))
    np.testing.assert_equal(pack['modes'],['FF','LL'])
    t=np.arange(8,92)
    np.testing.assert_equal(pack['t'],t)
    for j,day in enumerate(range(18+f*9,27+f*9)):
        date=dates[day]
        assert date==pack['dates'][j]
        truth=s[day,t[:,None]+np.arange(1,5)]
        for m,mode in enumerate(pack['modes']):
            def increment(k,w,time,flow,prev):
                inputs=[w,e[day,time]]
                tree=reg[1][k]
                if k>=3 and m:
                    tree=local[k-2]
                    flow,prev=flow[:,k:k+1],prev[:,k:k+1]
                return tree.predict(np.column_stack(inputs+[flow/1000,prev/1000]))
            errors=[]
            for lag in (4,3,2,1):
                u=t-lag
                inc=increment(4,s[day,u],u,q[day,u],q[day,u-1])
                errors.append(s[day,u+1,4]-np.clip(s[day,u,4]+inc,0,cap[4]))
            bias=np.mean(errors,axis=0)
            flags={}
            for a,pct in enumerate(pack['grid']):
                w=s[day,t]
                prev=q[day,t-1]
                for h in range(4):
                    time=t+h
                    flow=q[day,time]*(pct/100)
                    dx=np.stack([increment(k,w,time,flow,prev) for k in range(5)],axis=1)
                    w=w+dx
                    w[:,4]+=bias
                    w=np.clip(w,0,cap)
                    np.testing.assert_allclose(paths[m,a,j,:,h],w,atol=2e-14,rtol=0)
                    prev=flow
                response=paths[m,a,j]-paths[m,2,j]
                flags[str(pct)]=np.stack([(response[...,2:]>2-truth[...,2:]).any(-1),
                                          response[...,0]>4-truth[...,0]],axis=-1)
            for name in [*flags,'102-98']:
                v=(flags['102'].astype(int)-flags['98'] if name=='102-98' else flags[name].astype(int)-flags['100'])
                for k,label in enumerate(['DO','NH4']):
                    g=v[...,k]
                    row=daily.loc[f,date,mode,label,name]
                    np.testing.assert_allclose(row,[g.mean()*60,(g==1).sum(),(g==-1).sum()],atol=1e-12)
            signs=[]
            for ti,h in np.argwhere(flags['98'][...,0]!=flags['100'][...,0]):
                low=paths[m,0,j,ti,h,2:]-paths[m,2,j,ti,h,2:]
                high=paths[m,4,j,ti,h,2:]-paths[m,2,j,ti,h,2:]
                k=max(range(3),key=lambda k:abs(low[k]))
                signs.append(np.sign(low[k])*np.sign(high[k]))
            np.testing.assert_equal(mirror.loc[f,date,mode].values,[len(signs),signs.count(-1),signs.count(1),signs.count(0)])
starts=np.random.default_rng(0).integers(9,size=(3000,3,3))
tab=pd.read_csv(out/'intervals.csv')
assert len(tab)==24 and not tab.duplicated(['mode','target','dose']).any()
for row in tab.itertuples():
    group=daily.xs((row.mode,row.target,row.dose),level=('mode','target','dose')).sort_index()
    v=group.minutes.to_numpy().reshape(3,9)
    draws=sum(v[f,(starts[:,f]+h)%9].sum(1) for h in range(3) for f in range(3))/27
    np.testing.assert_allclose([row.mean,row.lo,row.hi,row.added,row.removed],[v.mean(),*np.quantile(draws,[.025,.975]),group.added.sum(),group.removed.sum()],atol=1e-12)
print('Verified all 2268 origins, 10 dose paths each, observed thresholds, mirrored signs, 648 daily rows and 24 intervals.')
