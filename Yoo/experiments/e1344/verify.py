"""Check all interventions, transitions, and weighted subset effects separately."""
import argparse
from math import comb
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=root/'e1344')
out=parser.parse_args().out
frame=pd.read_csv(out/'daily.csv').set_index(['fold','date','mask'])
assert frame.index.is_unique and len(frame)==432
src=np.load(root/'e1287/inputs.npz')
o=src['days'].argsort()
days,flow,exo=[src[k][o] for k in ('days','zone','exo')]
for f in range(3):
    z=np.load(out/f'fold{f}.npz'); prev=np.load(root/f'e1343/fold{f}.npz')
    upstream=np.load(root/f'e1342/fold{f}.npz')
    day=np.repeat(np.arange(18+9*f,27+9*f),20)
    u=np.tile(np.arange(7,84,4),9); v=u+4
    np.testing.assert_equal(z['dates'],days[day]); np.testing.assert_equal(z['u'],u)
    cmd=z['commands']; path=z['paths']
    np.testing.assert_equal(cmd[[0,15]],prev['air'][[1,2],:,4])
    np.testing.assert_equal(path[[0,15]],prev['second'][[1,2]])
    old=prev['air'][1,:,3]
    targets=prev['targets']
    history_path=upstream['paths'][0,3]
    bank,upper=joblib.load(root/f'e1322/models{f}.joblib')
    for mask in range(16):
        for w,(d,t) in enumerate(zip(day,v)):
            own=old[w]; record=flow[d,t]; actual_before=flow[d,t-1].sum()
            delta=(targets[2,w]-own.sum()) if mask&1 else (targets[1,w]-actual_before)
            requested=max(0,delta+(own.sum() if mask&2 else actual_before))
            cap=(own if mask&4 else record).sum()
            volume=requested if history_path[w,2,0]>4 else min(requested,cap)
            distribution=own if mask&8 else record
            shares=distribution/distribution.sum() if distribution.sum() else np.full(5,.2)
            np.testing.assert_allclose(cmd[mask,w],volume*shares,atol=1e-8,rtol=0)
        state=history_path[:,3]; last=old
        for k in range(4):
            x=np.column_stack((state,exo[day,v+k+1],cmd[mask]/1000,last/1000))
            state=np.clip(state+np.stack([model.predict(x) for model in bank[1]],1),0,upper)
            np.testing.assert_equal(state,path[mask,:,k])
            last=cmd[mask]
        for d in set(day):
            take=day==d; p=path[mask,take]
            vals=[(cmd[mask,take].sum()+old[take].sum())/20,p[:,-1,0].mean(),
                  (p[...,0]>4).sum()*15/20,(p[...,2:]>2).any(-1).sum()*15/20]
            np.testing.assert_allclose(vals,frame.loc[(f,days[d],mask)],atol=1e-9)
table=pd.read_csv(out/'intervals.csv').set_index(['metric','term'])
assert len(table)==26 and table.index.is_unique
starts=np.random.default_rng(0).integers(9,size=(3000,3,3))
for metric in frame.columns:
    p=frame[metric].unstack('mask').sort_index()
    effects={}
    for i,name in enumerate(('history','offset','hold','shares')):
        effects[name]=sum((p[m|(1<<i)]-p[m])/(4*comb(3,m.bit_count()))
                          for m in range(16) if not m&(1<<i))
    np.testing.assert_allclose(sum(effects.values()),p[15]-p[0],atol=1e-9)
    effects['Q-T']=p[15]-p[0]
    if metric in ('volume','terminal_nh4'):
        for name in ('history','offset','shares'):
            effects['hold-'+name]=effects['hold']-effects[name]
    for name,series in effects.items():
        a=series.to_numpy().reshape(3,9)
        sample=sum(a[f,(starts[:,f]+j)%9].sum(1) for f in range(3) for j in range(3))/27
        np.testing.assert_allclose(table.loc[metric,name].values,[a.mean(),*np.quantile(sample,[.025,.975])],atol=1e-9)
print('Verified 8640 commands and four-step paths, both archived endpoints, 432 day cells, subset weights and 26 intervals.')
