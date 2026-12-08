"""Rebuild the restricted fits, replay each saved transition, and check all estimates."""
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.getenv('E1326_OUT',root/'e1326'))
raw=np.load(root/'e1287/inputs.npz')
order=np.argsort(raw['days'])
dates,s,e,q=[raw[k][order] for k in ('days','state','exo','zone')]
scores=pd.read_csv(out/'forecast.csv').set_index(['date','mode'])
effects=pd.read_csv(out/'effects.csv').set_index(['date','mode','command','baseline'])
signs=pd.read_csv(out/'signs.csv').set_index(['date','mode','command','baseline','step'])
for f in range(3):
    z=np.load(out/f'fold{f}.npz'); prev=np.load(root/f'e1325/fold{f}.npz')
    original,hi=joblib.load(root/f'e1322/models{f}.joblib')
    models=joblib.load(out/f'models{f}.joblib'); bank=original[1]
    test=np.arange(18+9*f,27+9*f); train=np.arange(1,test[0]-2)
    np.testing.assert_array_equal(z['test'],dates[test])
    np.testing.assert_array_equal(z['train'],dates[train])
    paths=z['paths']
    np.testing.assert_array_equal(paths[0],prev['paths'][:,0])
    row,t=np.indices((len(train),95)).reshape(2,-1); d=train[row]
    row2,o=np.indices((9,89)).reshape(2,-1); di=test[row2]; o=o+3
    for j,mode in enumerate(('full','local','cyclic')):
        zones={'full':(), 'local':(2,3,4), 'cyclic':(3,4,2)}[mode]
        if j:
            for k,zone in enumerate(zones):
                x=np.column_stack((s[d,t],e[d,t],q[d,t,zone]/1000,q[d,np.maximum(0,t-1),zone]/1000))
                fitted=clone(bank[k+2]).set_params(monotonic_cst=[0]*14+[1,1]).fit(x,s[d,t+1,k+2]-s[d,t,k+2])
                np.testing.assert_array_equal(fitted.predict(x),models[mode][k].predict(x))
                assert all(np.array_equal(a.nodes,b.nodes) for aa,bb in zip(fitted._predictors,models[mode][k]._predictors) for a,b in zip(aa,bb))
        for c in range(3):
            air=prev['air'][c].reshape(-1,4,5)
            for h in range(4):
                state=paths[j,c,:,:,h-1].reshape(-1,5) if h else s[di,o]
                previous=air[:,h-1] if h else q[di,o-1]
                for k in range(5):
                    if j and k>=2:
                        zone=zones[k-2]; model=models[mode][k-2]
                        x=np.column_stack((state,e[di,o+h],air[:,h,zone]/1000,previous[:,zone]/1000))
                    else:
                        model=bank[k]
                        x=np.column_stack((state,e[di,o+h],air[:,h]/1000,previous/1000))
                    pred=np.clip(state[:,k]+model.predict(x),0,hi[k])
                    np.testing.assert_array_equal(pred.reshape(9,89),paths[j,c,:,:,h,k])
        for n,day in enumerate(test):
            t0=np.arange(3,92); date=dates[day]
            truth=s[day,t0+4]
            np.testing.assert_array_equal(z['truth'][n],s[day,t0[:,None]+np.arange(1,5)])
            for m,forecast in [(mode,paths[j,0,n,:,-1]),('persistence',s[day,t0])]:
                np.testing.assert_allclose(scores.loc[date,m], [f,np.mean(abs(forecast[:,4]-truth[:,4])),np.mean(abs(forecast[:,2:].max(1)-truth[:,2:].max(1)))],atol=1e-12)
            for c,b in ((1,0),(2,0),(2,1)):
                l,r=paths[j,c,n],paths[j,b,n]
                nl,nr=l[...,0],r[...,0]; dl,dr=l[...,2:].max(-1),r[...,2:].max(-1)
                key=(date,mode,z['commands'][c],z['commands'][b])
                np.testing.assert_allclose(effects.loc[key],[f,15*((nl>4).sum()-(nr>4).sum())/89,15*((dl>2).sum()-(dr>2).sum())/89,
                     np.mean(nl[:,-1]-nr[:,-1]),np.mean(dl[:,-1]-dr[:,-1]),np.mean(l[:,-1,4]-r[:,-1,4])],atol=1e-12)
                for h in (0,3):
                    v=l[:,h,4]-r[:,h,4]
                    np.testing.assert_array_equal(signs.loc[(*key,h+1)],[sum(v>0),sum(v<0),sum(v==0)])
    print('Verified fits, feature order, transitions and daily metrics in fold',f,flush=True)
starts=np.random.default_rng(0).integers(9,size=(3000,3,3))
idx=np.concatenate([9*f+(starts[:,f,j,None]+np.arange(3))%9 for f in range(3) for j in range(3)],axis=1)
for row in pd.read_csv(out/'intervals.csv').itertuples():
    if row.group=='forecast':
        a,b=[scores.xs(m,level='mode').sort_index()[row.metric].values for m in (row.arm,row.baseline)]
        d=a-b
    else:
        d=effects.xs((row.group,row.arm,row.baseline),level=('mode','command','baseline')).sort_index()[row.metric].values
    np.testing.assert_allclose([row.mean,row.lo,row.hi],[d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5])],atol=1e-12)
print('All 24 intervals verified.')
