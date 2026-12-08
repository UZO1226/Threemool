"""Validate projection by solving on intervals between its ordered breakpoints."""
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.getenv('E1338_OUT',root/'e1338'))
src=np.load(root/'e1287/inputs.npz')
order=np.argsort(src['days'])
days,flow,exo,state=(src[k][order] for k in ('days','zone','exo','state'))
daily=pd.read_csv(out/'daily.csv').set_index(['fold','date','model','metric'])
moves=pd.read_csv(out/'moves.csv').set_index(['fold','date','mix'])
assert daily.index.is_unique and len(daily)==108 and moves.index.is_unique and len(moves)==54


def linear_projection(x, lower, upper):
    if np.all((lower<=x)&(x<=upper)):
        return x
    points=np.unique(np.r_[lower-x,upper-x])
    candidates=np.clip(x+points[:,None],lower,upper)
    totals=candidates.sum(1)
    target=x.sum()
    i=np.searchsorted(totals,target)
    if i==0 or totals[i]==target:
        return candidates[i]
    fraction=(target-totals[i-1])/(totals[i]-totals[i-1])
    return candidates[i-1]+fraction*(candidates[i]-candidates[i-1])


for f in range(3):
    z=np.load(out/f'fold{f}.npz')
    old=np.load(root/f'e1337/fold{f}.npz')
    start=18+9*f
    train=flow[1:start-2]
    lo=train.min((0,1)); hi=train.max((0,1))
    for key,value in [('low',lo),('high',hi)]: np.testing.assert_array_equal(z[key],value)
    orig=old['air'][1:3]
    ok=np.array([all(lo.sum()<=row.sum()<=hi.sum() for arm in orig[:,i] for row in arm)
                 for i in range(orig.shape[1])])
    np.testing.assert_array_equal(z['keep'],ok)
    d=np.repeat(np.arange(start,start+9),21)[ok]
    u=np.tile(np.arange(7,88,4),9)[ok]
    np.testing.assert_array_equal(z['u'],u)
    np.testing.assert_array_equal(z['dates'],days[d])
    air=z['air']; paths=z['paths']; orig=orig[:,ok]
    np.testing.assert_array_equal(air[:2],orig)
    np.testing.assert_array_equal(paths[:2],old['paths'][1:3][:,:,ok])
    bank,upper=joblib.load(root/f'e1322/models{f}.joblib')
    for a,name in enumerate(['total','share']):
        projected=np.array([linear_projection(x,lo,hi) for x in orig[a].reshape(-1,5)]).reshape(orig[a].shape)
        np.testing.assert_allclose(air[a+2],projected,rtol=0,atol=5e-10)
        for m in range(2):
            previous=state[d,u+1]
            prior=flow[d,u]
            for h in range(4):
                x=np.column_stack([previous,exo[d,u+1+h],air[a+2,:,h]/1000,prior/1000])
                new=np.clip(previous+np.stack([model.predict(x) for model in bank[1]],axis=1),0,upper)
                if m:
                    new[:,4]=np.maximum(0,state[d,u+1,4]+(paths[a+2,0,:,h,4]-old['paths'][0,0,ok,h,4]))
                np.testing.assert_array_equal(new,paths[a+2,m,:,h])
                previous,prior=new,air[a+2,:,h]
        for day in old['dates']:
            mask=days[d]==day
            row=moves.loc[f,day,name]
            dif=abs(orig[a,mask]-air[a+2,mask])
            assert row.eligible==mask.sum() and row.modified==(dif>1e-9).any((1,2)).sum()
            if mask.any(): np.testing.assert_allclose(row.mean_moved_nm3,dif.sum()/8/mask.sum())
    for i,date in enumerate(days[start:start+9]):
        mask=days[d]==date
        for m,model in enumerate(['tree','anchored']):
            values=paths[:,m,mask]
            for metric,flags in [('nh4',values[...,0]>4),('do',(values[...,2:]>2).any(-1))]:
                row=daily.loc[f,date,model,metric]
                np.testing.assert_allclose(row.to_numpy(),flags.sum((1,2))*15/mask.sum() if mask.any() else np.full(4,np.nan))
intervals=pd.read_csv(out/'intervals.csv')
assert len(intervals)==20 and not intervals.duplicated(['model','metric','term']).any()
starts=np.random.default_rng(0).integers(9,size=(3000,3,3))
for r in intervals.itertuples():
    frame=daily.xs((r.model,r.metric),level=('model','metric')).sort_index()
    t,s,bt,bs=frame.to_numpy().T
    values={'original':s-t,'bounded':bs-bt,'change':(bs-bt)-(s-t),'total_change':bt-t,'share_change':bs-s}[r.term].reshape(3,9)
    samples=sum(values[f,(starts[:,f]+i)%9].sum(1) for i in range(3) for f in range(3))/27
    np.testing.assert_allclose([r.mean,r.lo,r.hi],[values.mean(),*np.quantile(samples,[.025,.975])],atol=1e-12)
print('Verified eligible windows, projected flows, all saved paths, daily scores and 20 intervals.')
print(moves.groupby('mix').agg({'eligible':'sum','modified':'sum','mean_moved_nm3':'mean'}))
print(daily.groupby(['model','metric']).mean())
