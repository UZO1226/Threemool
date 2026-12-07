"""Reconstruct raw three-hour windows and verify fitted probabilities and alarm counts."""
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.special import expit

out=Path(os.getenv('E1301_OUT','/home/jio/fcsrl_src/results/e1301'))
archive=Path('/home/jio/fcsrl_src/results/external-data-scout-20261201/Hofen/N2OEmissionsOperatingDataHofen.zip')
with ZipFile(archive) as z, z.open('raw_data/qgl_hof_raw.csv') as f:
    raw=pd.read_csv(f,nrows=24*(366+365),usecols=['_time','_f_nh4_s21_z1_cal','_f_nh4_s22_z1_cal'])
raw.index=pd.to_datetime(raw.pop('_time'),format='mixed').dt.round('h')
assert raw.index[0]==pd.Timestamp('2020-01-01') and raw.index[-1]==pd.Timestamp('2021-12-31 23:00')
assert (raw.index.to_series().diff().dropna()==pd.Timedelta(hours=1)).all()
pred=pd.read_csv(out/'predictions.csv.gz',parse_dates=['time'],float_precision='round_trip')
coef=pd.read_csv(out/'models.csv',float_precision='round_trip')
alarms=pd.read_csv(out/'alarms.csv',float_precision='round_trip')
brier=pd.read_csv(out/'brier.csv',float_precision='round_trip').set_index('lane')
start=pd.Timestamp('2021-07-01')
for lane,other in [(21,22),(22,21)]:
    obs=raw[[f'_f_nh4_s{lane}_z1_cal',f'_f_nh4_s{other}_z1_cal']].to_numpy()
    rows=[]
    for t in range(1,len(obs)-1):
        first,now,last=raw.index[t-1:t+2]
        if first.year!=last.year or first<start<=last: continue
        x0,z0=obs[t-1]; x,z=obs[t]; y=obs[t+1,0]
        v=np.array([x0,z0,x,z,y])
        if not np.isfinite(v).all() or min(v)<0 or x>4: continue
        rows.append((now,x,x-x0,z,z-z0,y,int(y>4)))
    data=pred[pred.lane==lane].set_index('time').sort_index()
    exact=pd.DataFrame(rows,columns='time x dx z dz future event'.split()).set_index('time')
    assert data.index.equals(exact.index)
    np.testing.assert_allclose(data[exact.columns],exact)
    for name in ['own','peer']:
        c=coef[(coef.lane==lane)&(coef.model==name)]
        a=data[c.feature].to_numpy()
        scaled=(a-c.center.to_numpy())/c.scale.to_numpy()
        p=expit(scaled@c.coefficient.to_numpy()+c.intercept.iloc[0])
        np.testing.assert_allclose(data[name],p,atol=1e-12)
        train=(data.split=='fit').to_numpy()
        residual=(p-data.event.to_numpy())[train]
        grad=scaled[train].T@residual+c.coefficient.to_numpy()
        assert max(abs(grad).max(),abs(residual.sum()))/train.sum()<1e-6
    np.testing.assert_allclose(data.slope,data.x+data.dx)
    test=data[data.index>=start]
    for a in alarms[alarms.lane==lane].itertuples():
        src=test if a.rule=='matched' else data[(data.index.year==2021)&(data.index<start)]
        neg=src.loc[src.event==0,a.method].sort_values(ascending=False)
        boundary=neg.iloc[len(neg)//20]
        flags=test[a.method]>boundary
        assert (int((flags & (test.event==1)).sum()),int((flags & (test.event==0)).sum()))==(a.tp,a.fp)
    delta=(test.peer-test.event)**2-(test.own-test.event)**2
    byweek=delta.groupby((test.index-start).days//7).agg(['sum','size']).reindex(range(27),fill_value=0)
    rng=np.random.default_rng(0)
    rep=[]
    for _ in range(3000):
        block=rng.choice(27,size=27)
        rep.append(byweek['sum'].values[block].sum()/byweek['size'].values[block].sum())
    np.testing.assert_allclose([delta.mean(),*np.percentile(rep,[2.5,97.5])],brier.loc[lane,['delta','lo','hi']],atol=1e-12)
    print(lane,'verified windows',len(data),'evaluation',len(test),'events',int(test.event.sum()),'weeks',test.index.to_period('W').nunique())
