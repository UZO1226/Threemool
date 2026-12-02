"""Replay measured zonal air and frozen neutral control from matched DARROW origins."""
import argparse
import os
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e1116'))
import feedback as base

OUT = Path(os.environ.get('E1122_OUT', base.ROOT / 'e1122'))
START = np.arange(12, 61, 12)
ONLINE = Path('/home/jio/사물/Yoo/data/dynamic-modeling-of-wastewater-treatment-process/train_val_test_online_dataset.csv')


def periods():
    result = {}
    for name, folder in [('train','e1112/train'), ('held','e1107/held'), ('dev_raw','e1107/dev_raw')]:
        with np.load(base.ROOT/f'{folder}.npz') as z:
            result[name] = z['day']
    assert list(map(len,result.values())) == [81,27,27]
    return result


def verify_inputs(daily, dates):
    first = pd.Timestamp(pd.read_csv(ONLINE,sep='\t',usecols=['DATETIME'],nrows=1).iloc[0,0])
    end = pd.Timestamp(str(dates[-1]))+pd.Timedelta(hours=23,minutes=57)
    count = int((end-first)/pd.Timedelta(minutes=15))+1
    frame = pd.read_csv(ONLINE,sep='\t',nrows=count,parse_dates=['DATETIME']).set_index('DATETIME')
    cols=['NH4','NO3','DO_1','DO_2','DO_3']
    zones=[f'Q_air_{i}' for i in range(1,6)]
    for day in dates:
        g=frame.loc[day]
        idx=pd.date_range(pd.Timestamp(str(day))+pd.Timedelta(minutes=12),periods=96,freq='15min')
        np.testing.assert_array_equal(g.index,idx)
        src=daily.day_data[day]
        for key, names in [('state',cols),('zone',zones)]:
            np.testing.assert_allclose(src[key],g[names],atol=1e-10,rtol=0)
        np.testing.assert_allclose(src['air'],g[zones].sum(axis=1),atol=1e-8,rtol=0)


def rollout(daily,dyn,fb,floor,days,start,length,neutral):
    # The final placeholder permits obs() after the midnight transition. Its value is never input.
    data={d:{k:np.concatenate([v,v[-1:]]) for k,v in daily.day_data[d].items()} for d in days}
    env=type(daily)(data,dyn)
    env.reset([(d,m) for d in days for m in range(5)])
    env.t=start
    env.state=env.x['state'][:,start].copy()
    env.prev_air=env.x['air'][:,max(0,start-1)].copy()
    env.prev_zone=env.x['zone'][:,max(0,start-1)].copy()
    path=[]
    for t in range(start,start+length):
        if neutral:
            _,val=base.T.p.advance(env,fb,1.,floor)
            path.append(val[:,1])
        else:
            zone=env.x['zone'][:,t]
            env.state=dyn.step(env.state,env.x['exo'][:,t],zone,env.prev_zone,env.member)
            env.prev_zone=zone
            env.t+=1
            path.append(env.state[:,0].copy())
    result=np.stack(path,-1).reshape(len(days),5,length)
    assert np.isfinite(result).all()
    return result


def run(fit,smoke):
    _,_,env,floor=base.T.base.world('raw')
    dyn,digest=base.load_dynamics(env,fit)
    fb=joblib.load(base.ROOT/'e225/feedback.joblib')
    groups=periods()
    verify_inputs(env,np.concatenate(list(groups.values())))
    OUT.mkdir(exist_ok=True,parents=True)
    for period,all_dates in groups.items():
        days=all_dates[:2] if smoke else all_dates
        state=np.stack([env.day_data[d]['state'] for d in days])
        zone=np.stack([env.day_data[d]['zone'] for d in days])
        frac=np.stack([env.day_data[d]['frac'] for d in days])
        air=zone.sum(-1)
        native=frac*np.clip(air,0,9000)[...,None]
        mismatch=np.max(np.abs(zone-native),axis=-1)>1e-6
        free,control=[rollout(env,dyn,fb,floor,days,0,96,n) for n in (False,True)]
        if period!='train':
            with np.load(base.OUT/f'{period}_{fit}.npz') as z:
                np.testing.assert_array_equal(control[:,:,:95].reshape(-1,95),z['trace'][0,:len(days)*5,:,1])
        short,neutral=[np.stack([rollout(env,dyn,fb,floor,days,j,24,n) for j in START],1)
                       for n in (False,True)]
        if not smoke:
            np.savez_compressed(OUT/f'{period}_{fit}.npz',day=days,fit=fit,digest=digest,
                start=START,state=state,zone=zone,native_zone=native,mismatch=mismatch,
                recorded=short,neutral=neutral,free=free,control=control)
        print(period,fit,len(days),'ok',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('fit',type=int,choices=base.FITS)
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    run(args.fit,args.smoke)
