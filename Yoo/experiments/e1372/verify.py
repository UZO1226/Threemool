"""Reconstruct forecasts by day and verify saved thresholds, cells and intervals."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=root/'e1372')
out=parser.parse_args().out
z=np.load(out/'origins.npz')
raw=np.load(root/'e1287/inputs.npz')
dates=list(z['dates'])
prior=sorted(np.load(root/'e1260/locked.npz')['days'])
table=pd.read_pickle(root/'e139/main/prefix148/prepared/data.pkl')['data']
models=pd.read_csv(out/'models.csv')
t=np.arange(4,92)
np.testing.assert_equal(dates,prior[68:])
np.testing.assert_equal(z['t'],t)
assert z['pred'].shape==(4,45,88,2)
for row in models.itertuples():
    days=dates[2*row.group:2*row.group+2]
    end=prior.index(days[0])
    train=prior[end-68:end]
    assert (train[0],train[-1])==(row.train_first,row.train_last)
    cut=[]
    for target in ['do3','nh4']:
        past=np.concatenate([table.loc[day,target].diff(4).abs().iloc[4:92] for day in train])
        cut.append(np.percentile(past,75))
    np.testing.assert_equal(z['cuts'][row.group],cut)
    path=Path(row.model)
    bank,cap=joblib.load(path if path.parent!=root/'e1372' else out/path.name)
    for day in days:
        d=list(raw['days']).index(day)
        pos=dates.index(day)
        s,e,q=(raw[k][d] for k in ('state','exo','zone'))
        cols=[4,0]
        np.testing.assert_equal(z['truth'][pos],s[t+4][:,cols])
        np.testing.assert_equal(z['high'][pos],np.abs(s[t][:,cols]-s[t-4][:,cols])>cut)
        np.testing.assert_equal(z['pred'][3,pos],s[t][:,cols])
        for arm in range(3):
            state=s[t].copy()
            last=q[t-1]
            for h in range(4):
                cur=q[t+h] if arm==0 else q[t-1] if arm==1 else q[t]
                external=e[t+h].copy() if arm<2 else e[t].copy()
                # The clock features are deterministic functions of the time stamp.
                if arm==2:
                    times=table.loc[day].index[t+h]
                    angle=(times.hour+times.minute/60)*2*np.pi/24
                    external[:,2:4]=np.column_stack([np.sin(angle),np.cos(angle)])
                x=np.c_[state,external,cur/1000,last/1000]
                state=np.clip(state+np.asarray([m.predict(x) for m in bank]).T,0,cap)
                last=cur
            np.testing.assert_allclose(state[:,cols],z['pred'][arm,pos],atol=1e-12,rtol=0)
ref=pd.read_csv(root/'e1371/arms.csv')
for row in ref.itertuples():
    day=getattr(row,row.side+'_day')
    i,j,k=dates.index(day),row.slot-4,['DO3','NH4'].index(row.target)
    np.testing.assert_allclose(z['pred'][[0,1,3],i,j,k],row.initial+np.array([row.recent,row.held,0.]),atol=1e-13)
daily=pd.read_csv(out/'daily_sums.csv').set_index(['target','group','day'])
report=pd.read_csv(out/'intervals.csv').set_index(['target','group','metric'])
starts=np.random.default_rng(0).integers(0,45,(3000,15))
idx=np.array([[(v+lag)%45 for v in block for lag in (0,1,2)] for block in starts])
for j,target in enumerate(z['targets']):
    err=abs(z['pred'][:,:,:,j]-z['truth'][:,:,j])
    for group in ('all','low','high'):
        mask=np.ones((45,88),bool) if group=='all' else z['high'][:,:,j]==(group=='high')
        totals=np.array([err[:,i,mask[i]].sum(1) for i in range(45)])
        n=mask.sum(1)
        np.testing.assert_allclose(daily.loc[(target,group),:].loc[dates].to_numpy(),np.c_[n,totals],atol=1e-12)
        for metric in ('F','H','K','P','F-P','K-P','F-H'):
            methods=list(z['methods'])
            v=totals[:,methods.index(metric[0])].copy()
            if len(metric)>1:
                v-=totals[:,methods.index(metric[-1])]
            den=n[idx].sum(1); ok=den>0
            ci=np.percentile(v[idx].sum(1)[ok]/den[ok],[2.5,97.5])
            np.testing.assert_allclose(report.loc[target,group,metric],[n.sum(),v.sum()/n.sum(),*ci,ok.sum()],atol=1e-12)
print('Verified 23 training date ranges and thresholds, 3960 origins, four methods, 40 linked prior arms, daily sums and 42 intervals.')
