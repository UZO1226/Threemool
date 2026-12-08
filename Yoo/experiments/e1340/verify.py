"""Independently fit the two frozen forecasting specifications and check the replay."""
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
out=Path(os.getenv('E1340_OUT', root/'e1340'))
src=np.load(root/'e1287/inputs.npz')
order=np.argsort(src['days'])
days,q,exo,state=(src[k][order] for k in ('days','zone','exo','state'))
daily=pd.read_csv(out/'daily.csv').set_index(['fold','date','arm','model']).sort_index()
support=pd.read_csv(out/'support.csv').set_index(['fold','arm'])
assert len(daily)==216 and daily.index.is_unique and len(support)==12 and support.index.is_unique


def example(d,u):
    total=q[d].sum(1)
    x=list(q[d,u-4:u].ravel())+list(exo[d,u-1])+[total[u]-total[u-1]]
    x.extend(state[d,u,[0,2,3,4]])
    x.extend((state[d,u]-state[d,u-1])[[0,2,3,4]])
    return x,total[u+1:u+5].mean()-total[u-1]


for fold in range(3):
    z=np.load(out/f'fold{fold}.npz'); prev=np.load(root/f'e1339/fold{fold}.npz')
    frozen=np.load(root/f'e1332/fold{fold}.npz')
    first=18+9*fold
    d=np.repeat(np.arange(first,first+9),21); u=np.tile(np.arange(7,88,4),9)
    np.testing.assert_array_equal(z['dates'],days[d]); np.testing.assert_array_equal(z['u'],u)
    np.testing.assert_array_equal(frozen['train'],days[1:first-2])
    train=[example(i,t) for i in range(1,first-2) for t in range(7,92)]
    x=np.array([row for row,_ in train]); y=np.array([v for _,v in train])
    test=np.array([example(i,t)[0] for i,t in zip(d,u)])
    origin=q[d,u]; before=q[d,u-1].sum(1)
    true=np.array([q[i,t+1:t+5].sum()/4 for i,t in zip(d,u)])
    for arm,cols,label in [(1,30,'known'),(2,38,'known_fresh')]:
        sub=x[:,:cols]; mu=sub.mean(0); sd=sub.std(0); sd[np.ptp(sub,axis=0)==0]=1
        a=(sub-mu)/sd; center=a.mean(0); a-=center
        beta=np.linalg.solve(a.T@a+np.eye(cols),a.T@(y-y.mean()))
        prediction=((test[:,:cols]-mu)/sd-center)@beta+y.mean()
        np.testing.assert_allclose(prediction,frozen[label][frozen['u']<=87,0],atol=1e-7,rtol=0)
        np.testing.assert_allclose(z['targets'][arm],before+prediction,atol=1e-7,rtol=0)
    np.testing.assert_allclose(z['targets'][3],true,atol=1e-9,rtol=0)
    np.testing.assert_array_equal(z['targets'][0],origin.sum(1))
    cmd=z['commands']; paths=z['paths']
    np.testing.assert_array_equal(paths[0],prev['paths'][0,0])
    np.testing.assert_allclose(paths[3],prev['paths'][0,2],rtol=0,atol=1e-9)
    np.testing.assert_allclose(cmd[3],prev['air'][0,2,:,0],rtol=0,atol=1e-9)
    banks,upper=joblib.load(root/f'e1322/models{fold}.joblib')
    lo=q[1:first-2].min((0,1)); hi=q[1:first-2].max((0,1))
    for a,arm in enumerate(['hold','known','water','future']):
        expected=np.array([b if a==0 else (b/b.sum() if b.sum() else np.full(5,.2))*max(t,0)
                           for b,t in zip(origin,z['targets'][a])])
        np.testing.assert_allclose(cmd[a],expected,atol=1e-10,rtol=0)
        srow=support.loc[fold,arm]
        assert srow.windows==len(u) and srow.outside==((cmd[a]<lo)|(cmd[a]>hi)).any(1).sum()
        assert srow.clipped==(z['targets'][a]<0).sum()
        for m,model in enumerate(['tree','anchored']):
            s=state[d,u+1]; prior=origin
            for h in range(4):
                features=np.column_stack([s,exo[d,u+1+h],cmd[a]/1000,prior/1000])
                s=np.clip(s+np.stack([reg.predict(features) for reg in banks[1]],1),0,upper)
                if m: s[:,4]=np.maximum(0,state[d,u+1,4]+(paths[a,0,:,h,4]-paths[0,0,:,h,4]))
                np.testing.assert_array_equal(s,paths[a,m,:,h]); prior=cmd[a]
            for day in np.unique(days[d]):
                subset=days[d]==day; p=paths[a,m,subset]; total=cmd[a,subset].sum(1)
                vals=[(p[...,0]>4).sum()*15/21,(p[...,2:]>2).any(-1).sum()*15/21,total.mean(),abs(total-true[subset]).mean()]
                np.testing.assert_allclose(daily.loc[fold,day,arm,model],vals,atol=1e-9)
table=pd.read_csv(out/'intervals.csv')
assert len(table)==24 and not table.duplicated(['model','metric','arm','baseline']).any()
starts=np.random.default_rng(0).integers(9,size=(3000,3,3))
for r in table.itertuples():
    frame=daily.xs('tree' if r.model=='common' else r.model,level='model')[r.metric].unstack('arm')
    v=(frame[r.arm]-frame[r.baseline]).values.reshape(3,9)
    sample=sum(v[f,(starts[:,f]+j)%9].sum(1) for f in range(3) for j in range(3))/27
    np.testing.assert_allclose([r.mean,r.lo,r.hi],[v.mean(),*np.quantile(sample,[.025,.975])],atol=1e-9)
print('Verified frozen forecasts, four commands, water quality states, reference paths and 24 intervals.')
print(daily.groupby(['arm','model']).mean().round(4))
print(support.groupby('arm').sum())
