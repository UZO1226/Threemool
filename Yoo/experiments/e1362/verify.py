"""Rebuild calibration from indexed transitions and validate every archived state."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
parser = argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=root/'e1362')
out = parser.parse_args().out
raw = np.load(root/'e1287/inputs.npz')
idx = raw['days'].argsort()
s,e,q,dates = [raw[key][idx] for key in ('state','exo','zone','days')]
daily = pd.read_csv(out/'daily.csv').set_index(['fold','date','mode','method','metric']).value
assert len(daily)==1404 and daily.index.is_unique
for f in range(3):
    base,limit = joblib.load(root/f'e1322/models{f}.joblib')
    local = joblib.load(root/f'e1326/models{f}.joblib')['local']
    pack = np.load(out/f'fold{f}.npz')
    t = np.arange(8,92)
    np.testing.assert_equal(pack['t'],t)
    np.testing.assert_equal(pack['modes'],['FF','LL'])
    np.testing.assert_equal(pack['methods'],['none','recent','previous'])
    np.testing.assert_equal(pack['arms'],['logged','reduced'])
    for j,day in enumerate(range(18+9*f,27+9*f)):
        date = dates[day]
        assert date==pack['dates'][j]
        for m,mode in enumerate(pack['modes']):
            def predict(k,w,ex,flow,prev):
                reg = base[1][k]
                if mode=='LL' and k>=3:
                    reg = local[k-2]
                    flow,prev = flow[:,k:k+1],prev[:,k:k+1]
                return reg.predict(np.column_stack((w,ex,flow/1000,prev/1000)))
            for b,method in enumerate(pack['methods']):
                correction = np.zeros(84)
                if b:
                    donor = day if method=='recent' else day-1
                    for lag in (1,2,3,4):
                        u = t-lag
                        inc = predict(4,s[donor,u],e[donor,u],q[donor,u],q[donor,u-1])
                        correction += (s[donor,u+1,4]-np.clip(s[donor,u,4]+inc,0,limit[4]))/4
                np.testing.assert_allclose(correction,pack['bias'][m,b,j],atol=1e-12)
                p = pack['paths'][m,b,j]
                for a,scale in enumerate([1,.98]):
                    w = s[day,t]
                    for h in range(4):
                        u = t+h
                        increments = np.stack([predict(k,w,e[day,u],q[day,u]*scale,q[day,u-1]*(scale if h else 1)) for k in range(5)],axis=1)
                        w = w+increments
                        w[:,4]+=pack['bias'][m,b,j]
                        w = np.clip(w,0,limit)
                        np.testing.assert_equal(w,p[a,:,h])
                def check(method,key,value):
                    np.testing.assert_allclose(daily.loc[f,date,mode,method,key],value,atol=1e-12)
                for h in (1,4):
                    check(method,f'mae{h*15}',abs(p[0,:,h-1,4]-s[day,t+h,4]).mean())
                    check('hold',f'mae{h*15}',abs(s[day,t,4]-s[day,t+h,4]).mean())
                for key,flag in [('do',(p[...,2:]>2).any(-1)),('nh',p[...,0]>4)]:
                    diff=flag[1].astype(int)-flag[0]
                    check(method,key+'_min',diff.mean()*60)
                    check(method,key+'_cut_only',(diff==1).sum())
                    check(method,key+'_log_only',(diff==-1).sum())
starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
table = pd.read_csv(out/'intervals.csv')
assert len(table)==58 and not table.duplicated(['mode','metric','method']).any()
for row in table.itertuples():
    w = daily.xs((row.mode,row.metric),level=('mode','metric')).unstack().sort_index()
    a,*b = row.method.split('_minus_')
    v = (w[a]-w[b[0]] if b else w[a]).to_numpy().reshape(3,9)
    draws = sum(v[f,(starts[:,f]+h)%9].sum(1) for h in range(3) for f in range(3))/27
    np.testing.assert_allclose([row.mean,row.lo,row.hi],[v.mean(),*np.quantile(draws,[.025,.975])],atol=1e-12)
print('Verified 2268 origins, all offsets, 12 paths per origin, 1404 daily cells and 58 intervals.')
