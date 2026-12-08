"""Independent construction of every command, replay, metric and interval."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=root/'e1355')
out=parser.parse_args().out
z=np.load(root/'e1287/inputs.npz')
order=z['days'].argsort()
days,s,e,q=[z[k][order] for k in ('days','state','exo','zone')]
df=pd.read_csv(out/'daily.csv').set_index(['fold','date','model','arm'])
gt=pd.read_csv(out/'gates.csv').set_index(['fold','date','model'])
assert df.index.is_unique and len(df)==216 and gt.index.is_unique and len(gt)==54
for f in range(3):
    raw=np.load(out/f'fold{f}.npz')
    paths,commands=raw['paths'],raw['air']
    banks,upper=joblib.load(root/f'e1322/models{f}.joblib')
    tree=joblib.load(root/f'e1352/model{f}.joblib')
    bank=banks[1]
    t=np.arange(8,92)
    np.testing.assert_equal(raw['t'],t)
    for j,day in enumerate(range(18+9*f,27+9*f)):
        date=days[day]
        assert raw['dates'][j]==date
        history=sorted(abs(s[i,k,4]-s[i,k-1,4]) for i in [day-2,day-1] for k in t)
        cut=np.interp(.95*167,np.arange(168),history)
        np.testing.assert_allclose(cut,raw['thresholds'][j],atol=1e-14)
        gate=(s[day,t,4]-s[day,t-1,4])>cut
        np.testing.assert_equal(raw['gates'][j],gate)
        previous=q[day,t-1]
        weights=previous[:,4]
        ratio=.10*weights[gate].sum()/weights.sum() if weights.sum() else 0.
        np.testing.assert_allclose(raw['ratio'][j],ratio)
        for a,arm in enumerate('LHGU'):
            cur=np.repeat(s[day,t][None],2,axis=0)
            prev=previous
            volume=0.
            for h in range(4):
                air=q[day,t+h] if arm=='L' else previous.copy()
                if arm=='G' and h==0: air[gate,4]*=.9
                if arm=='U' and h==0: air[:,4]*=1.-ratio
                np.testing.assert_allclose(air,commands[j,a,:,h],rtol=0,atol=1e-11)
                volume+=air.sum()/336
                for m in range(2):
                    x=np.column_stack((cur[m],e[day,t+h],air/1000,prev/1000))
                    dx=[reg.predict(x) for reg in bank]
                    if m:
                        x[:,4]=0
                        dx[4]=tree.predict(x)
                    cur[m]=np.clip(cur[m]+np.column_stack(dx),0,upper)
                    np.testing.assert_equal(cur[m],paths[j,m,a,:,h])
                prev=air
            for m,key in enumerate(['N','M']):
                pred=paths[j,m,a]; nh=pred[...,0]
                values=[volume,(nh>4).sum()*15/84,(pred[...,2:].max(-1)>2).sum()*15/84,nh[:,-1].mean()]
                np.testing.assert_allclose(df.loc[f,date,key,arm],values,atol=1e-9)
        for m,key in enumerate(['N','M']):
            first=paths[j,m,2,gate,0]-paths[j,m,1,gate,0]
            expected=[gate.sum(),np.sum(weights[gate]>0),first[:,4].sum(),first[:,0].sum(),
                      np.count_nonzero(first[:,4]),np.count_nonzero(first[:,0])]
            np.testing.assert_allclose(gt.loc[f,date,key],expected,atol=1e-12)
tab=pd.read_csv(out/'intervals.csv')
assert len(tab)==34 and not tab.duplicated(['model','metric','contrast']).any()
start=np.random.default_rng(0).integers(9,size=(3000,3,3))
for r in tab.itertuples():
    wide=df.xs(r.model,level='model')[r.metric].unstack()
    a,b=r.contrast.split('-')
    v=wide[a]-(.99*wide.L if b=='0.99L' else wide[b])
    arr=v.values.reshape(3,9)
    draws=sum(arr[f,(start[:,f]+j)%9].sum(1) for j in range(3) for f in range(3))/27
    np.testing.assert_allclose([r.mean,r.lo,r.hi],[arr.mean(),*np.quantile(draws,[.025,.975])],atol=1e-9)
print('Verified 2268 origin decisions, daily matched air, four command schedules, eight one-hour paths per origin, 216 daily rows, 54 gate rows and 34 intervals.')
