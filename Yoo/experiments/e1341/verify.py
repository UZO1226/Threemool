"""Check gate, dose, thresholds and intervals against the frozen inputs."""
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

root = Path('/home/jio/fcsrl_src/results')
out = Path(os.environ.get('E1341_OUT', root / 'e1341'))
daily = pd.read_csv(out/'daily.csv').set_index(['fold','date','arm','model'])
support = pd.read_csv(out/'support.csv').set_index(['fold','arm'])
activation = pd.read_csv(out/'activation.csv').set_index(['fold','date'])
assert len(daily) == 324 and daily.index.is_unique
assert len(support) == 18 and support.index.is_unique
assert len(activation) == 27 and activation.index.is_unique
with np.load(root/'e1287/inputs.npz') as source:
    order = np.argsort(source['days'])
    dates, state, env, flow = [source[k][order] for k in ('days','state','exo','zone')]
for f in range(3):
    first = 18 + f*9
    d = np.repeat(np.arange(first,first+9),21)
    u = np.tile(np.arange(7,88,4),9)
    with np.load(out/f'fold{f}.npz') as saved:
        air, paths, arms = saved['air'], saved['paths'], saved['arms']
        np.testing.assert_equal(saved['dates'],dates[d])
        np.testing.assert_equal(saved['u'],u)
        np.testing.assert_equal(saved['nh4_at_u'],state[d,u,0])
    with np.load(root/f'e1340/fold{f}.npz') as source:
        np.testing.assert_equal(paths[:2],source['paths'][[0,2]])
        np.testing.assert_equal(air[1,:,0],source['commands'][2])
    with np.load(root/f'e1337/fold{f}.npz') as source:
        np.testing.assert_equal(dates[d],np.repeat(source['dates'],21))
        np.testing.assert_equal(u,source['u'])
        np.testing.assert_equal(air[5],source['air'][3])
        np.testing.assert_equal(paths[5],source['paths'][3])
    for w,(day,t) in enumerate(zip(d,u)):
        hold, predicted = air[:2,w,0]
        np.testing.assert_equal(hold,flow[day,t])
        low = predicted.sum() < hold.sum()
        for a, use_water in ((2,low),(3,low or state[day,t,0]>4)):
            chosen = int(use_water)
            np.testing.assert_equal(air[a,w],air[chosen,w])
            np.testing.assert_equal(paths[a,:,w],paths[chosen,:,w])
    # Independently replay the daily matched control through both models.
    banks,upper = joblib.load(root/f'e1322/models{f}.joblib')
    for m in range(2):
        s, prior = state[d,u+1], flow[d,u]
        for h in range(4):
            cmd = air[4,:,h]
            x = np.column_stack((s,env[d,u+1+h],cmd/1000,prior/1000))
            s = np.clip(s+np.column_stack([reg.predict(x) for reg in banks[1]]),0,upper)
            if m:
                s[:,4] = np.maximum(0,state[d,u+1,4]+(paths[4,0,:,h,4]-paths[0,0,:,h,4]))
            np.testing.assert_equal(s,paths[4,m,:,h])
            prior = cmd
    train = flow[1:first-2]
    for a,arm in enumerate(arms):
        outside = ((air[a]<train.min((0,1)))|(air[a]>train.max((0,1)))).any((1,2))
        np.testing.assert_equal(support.loc[f,arm].values,[189,outside.sum()])
    for day in sorted(set(d)):
        take = d==day
        factor = air[3,take].sum() / air[0,take].sum()
        np.testing.assert_allclose(air[4,take],air[0,take]*factor,rtol=1e-14)
        high = state[d[take],u[take],0]>4
        diff = air[1,take,0].sum(-1) - air[0,take,0].sum(-1)
        counts = [21,high.sum(),(diff<0).sum(),((diff>0)&high).sum(),((diff>0)&~high).sum()]
        np.testing.assert_equal(activation.loc[f,dates[day]].values,counts)
        for a,arm in enumerate(arms):
            for m,model in enumerate(('tree','anchored')):
                p = paths[a,m,take]
                vals = [(p[...,0]>4).sum()*15/21,(p[...,2:]>2).any(-1).sum()*15/21,
                        air[a,take].sum()/84]
                np.testing.assert_allclose(daily.loc[f,dates[day],arm,model],vals,rtol=0,atol=1e-9)
table = pd.read_csv(out/'intervals.csv')
assert len(table)==25 and not table.duplicated(['model','metric','baseline']).any()
starts = np.random.default_rng(0).integers(9,size=(3000,3,3))
for row in table.itertuples():
    model = 'tree' if row.model=='common' else row.model
    frame = daily.xs(model,level='model')[row.metric].unstack('arm').sort_index()
    delta = (frame.gate-frame[row.baseline]).values.reshape(3,9)
    sample = sum(delta[f,(starts[:,f]+j)%9].sum(1) for f in range(3) for j in range(3))/27
    np.testing.assert_allclose([row.mean,row.lo,row.hi],[delta.mean(),*np.quantile(sample,[.025,.975])],atol=1e-9)
print('Verified 567 origin decisions, six schedules and their paths, daily volumes, thresholds, support and 25 intervals.')
print(activation.sum())
print(daily.groupby(['arm','model']).mean().round(4))
print(support.groupby('arm').sum())
