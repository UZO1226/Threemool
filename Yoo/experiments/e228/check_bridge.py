"""Check midnight transitions against the timestamp-indexed source and native GBMs."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from replay_day import f


def audit(root,w):
    dates,env,_=f.inputs(root,w,exact=True)
    prep=pd.read_pickle(root/'e139/main/prefix108/prepared/data.pkl')
    names=['air1','air2','air3','air4','air5']
    fallback=np.array([prep['zone_fractions'][k] for k in names])
    exo=['q_in','temp','sin','cos','inf_s_nh','inf_s_nd','inf_x_nd','inf_s_s','inf_x_s']
    data=prep['data']
    with np.load(root/f'e228/{w}/history.npz') as z:
        eligible=np.unique(z['day'][z['keep']])
        days=eligible[[0,len(eligible)//2,-1]]
        rows=np.flatnonzero(np.isin(z['day'],days))
        carry_rows=np.searchsorted(np.flatnonzero(z['keep']),rows)
        ep=z['day'][rows]
        starts=pd.to_datetime(ep)+pd.Timedelta(minutes=12)
        members=z['member'][rows]
        arms=['record','e223','e223_restore','e224','e224_restore']
        stored=np.stack([z[a][rows] for a in arms],axis=1)
        next_values=np.stack([z[a+'_next'][carry_rows] for a in arms],axis=1)
        state=np.repeat(data.loc[starts,['nh4','no3','do1','do2','do3']].to_numpy(),len(arms),axis=0)
        prev=np.repeat(data.loc[starts,names].to_numpy(),len(arms),axis=0)
        for i in range(120):
            records=data.loc[starts+pd.Timedelta(minutes=15*i)]
            zones=records[names].to_numpy()
            total=zones.sum(axis=1,keepdims=True)
            frac=np.where(total>1,zones/np.maximum(total,1),fallback)
            air=stored[:,:,i,0].ravel() if i<95 else np.repeat(records.air.to_numpy(),len(arms))
            zone=air[:,None]*np.repeat(frac,len(arms),axis=0)
            state=env.dyn.step(state,np.repeat(records[exo].to_numpy(),len(arms),axis=0),
                               zone,prev,np.repeat(members,len(arms)))
            prev=zone
            expected=stored[:,:,i,1:] if i<95 else next_values[:,:,i-95]
            np.testing.assert_allclose(np.c_[state[:,0],state[:,2:].max(1)].reshape(expected.shape),expected,rtol=0,atol=1e-8)
    print(w,'timestamp-indexed replay verified',len(rows)*len(arms)*120,'transitions over three boundaries')


if __name__=='__main__':
    audit(Path(sys.argv[1]),sys.argv[2])
