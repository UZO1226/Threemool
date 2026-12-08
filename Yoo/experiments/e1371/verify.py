"""Rebuild arm scores and resampled intervals from scalar rollouts."""
from pathlib import Path
import argparse
import joblib
import numpy as np
import pandas as pd

root=Path('/home/jio/fcsrl_src/results')
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=root/'e1371')
out=parser.parse_args().out
src=np.load(root/'e1287/inputs.npz')
allowed=sorted(np.load(root/'e1260/locked.npz')['days'])
windows=pd.read_csv(root/'e1294/windows.csv')
record=pd.read_csv(out/'arms.csv').set_index(['pair','slot','side','target']).sort_index()
tr=pd.read_csv(out/'training.csv')
assert len(record)==80 and record.index.is_unique and len(tr)==15*68
old=joblib.load(root/'e1370/models.joblib')
def predict(model,d,t,held):
    bank,cap=model
    state=src['state'][d,t].copy()
    for h in range(4):
        slot=t+h
        a=t-1 if held else slot
        b=t-1 if held else slot-1
        x=np.r_[state,src['exo'][d,slot],src['zone'][d,a]/1000,src['zone'][d,b]/1000][None]
        state=np.clip(state+np.array([m.predict(x)[0] for m in bank]),0,cap)
    return state

scores=[]
for pair,group in windows.groupby('pair'):
    first=min(min(group.cut_day),min(group.stable_day))
    end=allowed.index(first)
    assert tr[tr.pair==pair].train.tolist()==allowed[end-68:end]
    assert set(tr[tr.pair==pair].first_eval)=={first}
    recent=joblib.load(out/f'model{pair}.joblib')
    rows=[]
    for row in group.itertuples():
        for side in ('cut','stable'):
            d=list(src['days']).index(getattr(row,side+'_day'))
            t=row.slot
            start=src['state'][d,t]
            truth=src['state'][d,t+4]-start
            predicted=np.stack([predict(old,d,t,False),predict(recent,d,t,False),predict(recent,d,t,True),start])-start
            for name,j in [('NH4',0),('DO3',4)]:
                arm=record.loc[pair,t,side,name]
                np.testing.assert_allclose(arm[['old','recent','held','persist']].to_numpy(float),predicted[:,j],rtol=0,atol=1e-13)
                np.testing.assert_allclose([arm.initial,arm.observed],[start[j],truth[j]],atol=1e-13)
            rows.append(predicted-truth)
    errors=np.array(rows).reshape(-1,2,4,5)
    for name,j in [('NH4',0),('DO3',4)]:
        v=errors[:,:,:,j]
        ae=np.abs(v).mean(axis=(0,1))
        pe=np.abs((v[:,0]-v[:,1]).mean(axis=0))
        scores.append([name,pair,*ae,ae[1]-ae[0],ae[1]-ae[3],v[:,:,1].mean(),v[:,:,0].mean(),*pe,pe[1]-pe[2]])
cols=['target','pair','arm_old','arm_recent','arm_held','arm_persist','arm_recent-old','arm_recent-persist',
      'bias_recent','bias_old','pair_old','pair_recent','pair_held','pair_persist','pair_recent-held']
table=pd.DataFrame(scores,columns=cols).set_index(['target','pair']).sort_index()
saved=pd.read_csv(out/'pairs.csv').set_index(['target','pair']).sort_index()
assert table.index.equals(saved.index)
np.testing.assert_allclose(table,saved[table.columns],atol=1e-13)
report=pd.read_csv(out/'intervals.csv').set_index(['target','measure'])
draw=np.random.default_rng(0).choice(15,(3000,15),replace=True)
for target in ('NH4','DO3'):
    values=table.loc[target].to_numpy()
    boot=np.stack([values[k].mean(0) for k in draw])
    expect=np.vstack([values.mean(0),np.percentile(boot,[2.5,97.5],axis=0)]).T
    np.testing.assert_allclose(report.loc[target].loc[table.columns],expect,atol=1e-13)
print('Verified 15 date splits, 40 measured starts and endpoints, 120 scalar four-step paths, 30 pair summaries and 26 intervals.')
