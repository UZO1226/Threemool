"""Reconstruct schedules, recursive transitions, endpoint counts and paired intervals."""
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.getenv('E1339_OUT',root/'e1339'))
data=np.load(root/'e1287/inputs.npz')
dates=list(data['days'])
state,env,zone=(data[k] for k in ('state','exo','zone'))
daily=pd.read_csv(out/'daily.csv').set_index(['fold','date','source','model','metric']).sort_index()
intervals=pd.read_csv(out/'intervals.csv')
assert len(daily)==216 and daily.index.is_unique and len(intervals)==32
assert not intervals.duplicated(['source','model','metric','arm','baseline']).any()
for fold in range(3):
    z=np.load(out/f'fold{fold}.npz'); old=np.load(root/f'e1338/fold{fold}.npz')
    u=np.tile(np.arange(7,88,4),9)
    ds=np.repeat(sorted(dates)[18+9*fold:27+9*fold],21)
    np.testing.assert_array_equal(ds,z['dates'])
    np.testing.assert_array_equal(u,z['u'])
    d=np.array([dates.index(day) for day in ds])
    banks,upper=joblib.load(root/f'e1322/models{fold}.joblib')
    paths=z['paths']
    for i,source in enumerate(['raw','bounded']):
        v=old['air'][2*i]; air=z['air'][i]
        np.testing.assert_array_equal(paths[i,1],old['paths'][2*i])
        for h in range(4):
            np.testing.assert_array_equal(air[0,:,h],zone[d,u])
            np.testing.assert_array_equal(air[1,:,h],v[:,h])
            np.testing.assert_allclose(air[2,:,h],sum(v[:,k] for k in range(4))/4)
            np.testing.assert_array_equal(air[3,:,h],v[:,3-h])
        for j in (2,3):
            np.testing.assert_allclose(air[j].sum(1),air[1].sum(1),rtol=0,atol=1e-9)
        if source=='bounded':
            assert np.all(air[1:]>=old['low']-1e-10) and np.all(air[1:]<=old['high']+1e-10)
        for m,model in enumerate(['tree','anchored']):
            for j in range(4):
                s=state[d,u+1]; prev=zone[d,u]
                for h in range(4):
                    x=np.column_stack([s,env[d,u+1+h],air[j,:,h]/1000,prev/1000])
                    s=np.clip(s+np.stack([reg.predict(x) for reg in banks[1]],1),0,upper)
                    if m:
                        s[:,4]=np.maximum(0,state[d,u+1,4]+(paths[i,j,0,:,h,4]-paths[i,0,0,:,h,4]))
                    np.testing.assert_array_equal(s,paths[i,j,m,:,h])
                    prev=air[j,:,h]
            for metric,flags in [('nh4',paths[i,:,m,...,0]>4),('do',(paths[i,:,m,...,2:]>2).any(-1))]:
                win=flags.sum(-1)*15
                np.testing.assert_array_equal(win[1]-win[0],(win[2]-win[0])+(win[1]-win[2]))
                for day in np.unique(ds):
                    np.testing.assert_allclose(daily.loc[fold,day,source,model,metric],win[:,ds==day].mean(1))
                if i==1:
                    delta=flags[1].astype(int)-flags[2]
                    print(fold,model,metric,'original-flat increased, decreased transitions:',
                          (delta>0).sum(),(delta<0).sum(),'mean minutes',delta.sum()*15/len(ds))
starts=np.random.default_rng(0).integers(9,size=(3000,3,3))
for r in intervals.itertuples():
    df=daily.xs((r.source,r.model,r.metric),level=('source','model','metric')).sort_index()
    v=(df[r.arm]-df[r.baseline]).to_numpy().reshape(3,9)
    samples=sum(v[f,(starts[:,f]+h)%9].sum(1) for f in range(3) for h in range(3))/27
    np.testing.assert_allclose([r.mean,r.lo,r.hi],[v.mean(),*np.percentile(samples,[2.5,97.5])],atol=1e-12)
print('All schedules, zone volumes, states, 216 daily rows and 32 intervals verified.')
