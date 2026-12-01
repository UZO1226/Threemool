"""Audit the previous cycle matches using raw timestamp joins."""
from pathlib import Path
import numpy as np
import pandas as pd

BASE=Path('/home/jio/fcsrl_src/results')
DATA=BASE/'external-data-scout-20261201/Uster/Uster_MonitoringData.csv'
OUT=BASE/'e181/main'


def read_train():
    df=pd.read_csv(DATA,encoding='latin1')
    df.columns=[c.split(' [')[0] for c in df]
    df.index=pd.to_datetime(df.pop('Time'),format='%d-%m-%Y %H:%M:%S')
    return df.loc['2018-04-01':'2018-11-30']


def audit(df):
    root=BASE/'e180/main'
    c=pd.read_csv(root/'cycles.csv',index_col='id',parse_dates=['start','time','pre_drop'])
    pairs=pd.read_csv(root/'pairs.csv').query('air_diff >= 100')
    rows=[]
    for q in c.itertuples():
        k=q.tank
        i,j,h=df.index.get_indexer([q.time,q.pre_drop,q.start])
        # Use an earlier off-air interval; its ending timestamp is no later than t.
        left=max(1,i-18)
        air=df[f'airflow_SB{k}'].to_numpy()
        do=df[f'DO_SB{k}'].to_numpy()
        nh=df[f'NH4_SB{k}'].to_numpy()
        slopes=np.flatnonzero((air[left-1:i]<=50)&(air[left:i+1]<=50)&
                              (air[left-1:i]>=0)&(air[left:i+1]>=0)&
                              (do[left-1:i]>=0)&(do[left:i+1]>=0))
        last=left+slopes[-1] if len(slopes) else None
        decay=3*(do[last-1]-do[last]) if last is not None else np.nan
        target=np.flatnonzero(nh[i:j+1]<1)
        off_before_drop=np.any((air[i:j+1]>=0)&(air[i:j+1]<=50)&(do[i:j+1]>=0)&(do[i:j+1]<=.5))
        rows.append((q.Index,k,do[i],do[i+1],df[f'TS_SB{k}'].iat[i],decay,
                     target[0] if len(target) else np.nan,off_before_drop,nh[j]))
    values=pd.DataFrame(rows,columns=['id','tank','do','do20','ts','off_decay','lag','off_low_do','end_nh']).set_index('id')
    hi,lo=[values.loc[pairs[key]].reset_index(drop=True) for key in ['high','low']]
    for key in ['do','do20','ts','off_decay']:
        mask=hi[key].notna() & lo[key].notna()
        a,b=hi.loc[mask,key],lo.loc[mask,key]
        print(key,'complete pairs, means, SMD',len(a),a.mean(),b.mean(),(a.mean()-b.mean())/np.sqrt((a.var()+b.var())/2))
    delta=hi.lag-lo.lag
    print('later earlier tie unavailable',sum(delta>0),sum(delta<0),sum(delta==0),sum(delta.isna()))
    print('tank4 high low',sum(hi.tank==4),sum(lo.tank==4))
    print('end raw p50,p99',values.end_nh.quantile([.5,.99]).tolist(),'within 20 min',sum(values.lag<=1),'/',len(c))
    print('low DO and air before drop',sum(values.off_low_do),'/',len(c))
    assert len(hi)==687 and sum(delta>0)==139 and sum(hi.tank==4)==215


if __name__=='__main__':
    audit(read_train())
