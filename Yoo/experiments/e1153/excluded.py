"""Refit the decision-side dynamics without the dates of the evaluated block."""
import hashlib
import os
from copy import copy
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1145'))
import forecast
base=forecast.base
ROOT=forecast.ROOT
PREP=base.previous.prev.PREP
RAW=Path(os.getenv('E1153_OUT',ROOT/'e1153'))
TABLES=Path(os.getenv('E1153_TABLES',HERE))
QS=forecast.QS
FITS=forecast.FITS


def save(name,**data):
    RAW.mkdir(exist_ok=True,parents=True)
    tmp=RAW/(name+'.part.npz')
    np.savez_compressed(tmp,**data)
    tmp.replace(RAW/(name+'.npz'))


def model_path(fold,seed):
    return RAW/f'model_{fold}_{seed}.pkl'


def load_model(env,fold,seed):
    leaf=copy(env)
    leaf.dyn=type(env.dyn)(model_path(fold,seed))
    base.REF.evaluation.reuse_identical_predictions(leaf)
    return leaf.dyn


def train_calibrate(fold,seed):
    days,members,train,held=forecast.split(fold)
    source=pd.read_pickle(PREP/'data.pkl')
    original=source['days']['train']
    use=[d for d in original if d not in set(days[held])]
    assert len(original)==108 and len(use)==len(set(use))==81 and set(days[train])<=set(use)
    assert not set(use)&set(days[held])
    frame=pd.concat([source['data'].loc[d] for d in use])
    np.testing.assert_array_equal(frame.index.strftime('%Y-%m-%d').unique(),use)
    assert len(frame)==81*96
    RAW.mkdir(exist_ok=True,parents=True)
    path=model_path(fold,seed)
    tmp=path.with_suffix('.part.pkl')
    base.REF.T.base.f.park.choices.folds.train_gbm(frame,dict(train=use,val=use[int(.8*len(use)):]),tmp,seed=seed)
    tmp.replace(path)
    env,floor,fb=base.setup()
    model=load_model(env,fold,seed)
    cal=forecast.Calendar(env,days[train])
    episodes=[(d,m) for d in days[train] for m in members]
    env.reset(episodes)
    with np.load(ROOT/'e1112/train.npz') as z:
        states=z['state'].reshape(81,4,7,13)[train].reshape(-1,7,13)
    raw=[]
    for j in range(6):
        for _ in range(12):
            base.advance(env,fb,1.,floor)
        np.testing.assert_array_equal(env.obs(),states[:,j+1,:11])
        raw.append(forecast.masked.daily_score(env,np.arange(len(episodes)),'persist',cal,[model],fb,floor))
    save(f'fit_{fold}_{seed}',fit_days=np.array(use),cal_days=days[train],held=days[held],signal=raw,
         digest=hashlib.sha256(path.read_bytes()).hexdigest())
    print('trained and calibrated',fold,seed,flush=True)


def thresholds():
    for fold in range(3):
        days,_,train,held=forecast.split(fold)
        parts=[]
        for seed in base.OLD:
            with np.load(RAW/f'fit_{fold}_{seed}.npz') as z:
                np.testing.assert_array_equal(z['cal_days'],days[train])
                np.testing.assert_array_equal(z['held'],days[held])
                assert not set(z['held'])&set(z['fit_days'])
                parts.append(z['signal'])
        with np.load(ROOT/'e1112/train.npz') as z:
            nh=z['state'][:,1:,0].reshape(81,4,6)[train].reshape(-1,6).T
        look=np.mean(parts,axis=0)
        n,h=np.sort(nh,axis=-1),np.sort(look,axis=-1)
        blend=np.array([(base.REF.percentile(n[j],nh[j])+base.REF.percentile(h[j],look[j]))/2 for j in range(6)])
        save(f'cal_{fold}',level=n,history=h,cuts=np.quantile(blend,QS/100,axis=1),held=days[held],train=days[train])


def evaluate(fold,fit):
    env,floor,fb=base.setup()
    models=[load_model(env,fold,s) for s in base.OLD]
    env.dyn,digest=base.previous.dynamics(env,fit)
    days,_,train,held=forecast.split(fold)
    cal=forecast.Calendar(env,days[train])
    with np.load(RAW/f'cal_{fold}.npz') as z:
        np.testing.assert_array_equal(z['held'],days[held])
        n,h,cuts=z['level'],z['history'],z['cuts']
    episodes=[(d,m) for d in days[held] for m in range(5)]
    size=len(episodes)
    obs=env.reset(episodes*len(QS))
    episode=np.tile(np.arange(size),len(QS))
    codes=np.zeros((len(QS),size),int)
    trace=np.empty((len(QS),size,95,3))
    signals=np.empty((len(QS),size,6))
    for t in range(95):
        j=t//12-1
        if 0<=j<6 and t%12==0:
            key=64*episode+codes.ravel()
            _,indices,inverse=np.unique(key,return_index=True,return_inverse=True)
            look=forecast.masked.daily_score(env,indices,'persist',cal,models,fb,floor)[inverse].reshape(codes.shape)
            signals[:,:,j]=look
            mixed=(base.REF.percentile(h[j],look)+base.REF.percentile(n[j],obs[:,0]).reshape(codes.shape))/2
            codes+=(mixed<=cuts[:,j,None])*(1<<j)
        scale=np.where(codes.ravel()&(1<<j),.9,1.) if 0<=j<6 else 1.
        obs,v=base.advance(env,fb,scale,floor)
        trace[:,:,t]=v.reshape(len(QS),size,3)
    metrics=base.REF.metrics(trace)
    with np.load(ROOT/f'e1143/fit_{fit}.npz') as lib:
        assert lib['digest'].item()==digest
        np.testing.assert_array_equal(lib['day'][held],days[held])
        idx=(held[:,None]*5+np.arange(5)).ravel()
        np.testing.assert_array_equal(metrics,lib['metrics'][codes,idx])
    save(f'eval_{fit}_{fold}',day=days[held],signals=signals,codes=codes,metrics=metrics,digest=digest)
    print('evaluated',fold,fit,flush=True)


if __name__=='__main__':
    phase=sys.argv[1]
    if phase=='thresholds':
        thresholds()
    elif phase in ('train','eval'):
        fold,seed=map(int,sys.argv[2:])
        assert fold in range(3) and seed in (base.OLD if phase=='train' else FITS)
        (train_calibrate if phase=='train' else evaluate)(fold,seed)
    else:
        raise ValueError(phase)
