"""교정일 단위로 옮긴 예측 점수로 다섯 기간의 폭기 제어를 실행한다."""
from pathlib import Path
import os
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1152'))
from cross_blend import base, ROOT, FITS, QS, BITS
OUT=Path(os.getenv('E1156_OUT', ROOT/'e1156'))
TABLES=Path(os.getenv('E1156_TABLES', HERE))
SEEDS=tuple(range(115600,115620))
SCHEDULE=(np.arange(64)[:,None]&BITS)!=0
LATER=('held','dev_raw')
pct=base.REF.percentile

def save(name,**kw):
    OUT.mkdir(exist_ok=True,parents=True)
    tmp=OUT/(name+'.part.npz')
    np.savez_compressed(tmp,**kw)
    tmp.replace(OUT/(name+'.npz'))

def calibration():
    with np.load(ROOT/'e1112/train.npz') as z:
        days=z['day']
        states=z['state'][:,1:,0].reshape(81,4,6)
    for group in range(5):
        early=group<3
        calfile=ROOT/(f'e1152/cal_{group}.npz' if early else 'e1151/thresholds.npz')
        with np.load(calfile) as z:
            hist,level=z['history'],z['level']
            indices=np.flatnonzero(np.isin(days,z['train'])) if early else np.arange(81)
            caldays=days[indices]
            actual_cuts=z['cuts']
            if early:
                test=z['held']
            else:
                with np.load(ROOT/f'e1151/{LATER[group-3]}_{FITS[0]}.npz') as late:
                    test=late['day']
        assert not set(caldays)&set(test)
        sources=[]
        for fit in base.OLD:
            path=ROOT/(f'e1145/cal_{fit}_{group}.npz' if early else f'e1135/train_{fit}.npz')
            with np.load(path) as z:
                np.testing.assert_array_equal(z['train' if early else 'day'],caldays)
                sources.append(z['scores'][:,list(z['modes']).index('persist')])
        signal=np.mean(sources,axis=0)
        nh=states[indices].reshape(-1,6).T
        np.testing.assert_array_equal(np.sort(signal,axis=1),hist)
        np.testing.assert_array_equal(np.sort(nh,axis=1),level)
        h=np.array([pct(s,v) for s,v in zip(hist,signal)]).reshape(6,-1,4)
        n=np.array([pct(s,v) for s,v in zip(level,nh)]).reshape(6,-1,4)
        np.testing.assert_allclose(np.quantile(((h+n)/2).reshape(6,-1),QS/100,axis=1),actual_cuts,rtol=0,atol=1e-15)
        cuts=[]; donors=[]; members=[]; perms=[]; noise=[]
        for seed in SEEDS:
            perm=np.random.default_rng([seed,min(3,group),0]).permutation(len(caldays))
            rng=np.random.default_rng([seed,group,1])
            donor=rng.integers(len(caldays),size=27)
            member=rng.integers(4,size=(27,5))
            blend=(h[:,perm]+n)/2
            cuts.append(np.quantile(blend.reshape(6,-1),QS/100,axis=1))
            noise.append(h[:,donor[:,None],member].reshape(6,135))
            donors.append(donor);members.append(member);perms.append(perm)
        save(f'cal_{group}',day=test,train=caldays,noise=noise,cuts=cuts,perm=perms,donor=donors,
             member=members,level=level,hist=hist,source=h,nh=n,real=actual_cuts)

def library(env,fb,floor,days):
    states=[];outcomes=[]
    for first in range(0,len(days),9):
        episodes=[(d,m) for d in days[first:first+9] for m in range(5)]
        size=len(episodes)
        obs=env.reset(episodes*64)
        trace=np.empty((64,size,95,3))
        current=[]
        for t in range(95):
            j=t//12-1
            if 0<=j<6 and t%12==0:
                current.append(obs[:,0].reshape(64,size).copy())
            factor=np.repeat(np.where(SCHEDULE[:,j],.9,1.),size) if 0<=j<6 else 1.
            obs,m=base.advance(env,fb,factor,floor)
            trace[:,:,t]=m.reshape(64,size,3)
        states.append(current)
        outcomes.append(base.REF.metrics(trace))
    return np.concatenate(states,axis=2),np.concatenate(outcomes,axis=1)

def run(group,fit):
    env,floor,fb=base.setup()
    env.dyn,digest=base.previous.dynamics(env,fit)
    with np.load(OUT/f'cal_{group}.npz') as z:
        days=z['day']
        level,history,real,cuts,noise=(z[k] for k in ('level','hist','real','cuts','noise'))
    state,metrics=library(env,fb,floor,days)
    ids=np.arange(len(days)*5)
    if group<3:
        with np.load(ROOT/f'e1143/fit_{fit}.npz') as z:
            assert digest==z['digest'].item()
            ix=np.flatnonzero(np.isin(z['day'],days))
            np.testing.assert_array_equal(z['day'][ix],days)
            np.testing.assert_array_equal(metrics,z['metrics'][:,(ix[:,None]*5+np.arange(5)).ravel()])
        with np.load(ROOT/f'e1152/eval_{fit}_{group}.npz') as z:
            signal,lc=z['signals'],z['codes']
        with np.load(ROOT/f'e1144/controls_{fit}.npz') as z:
            nc=z['codes'][group,1:].reshape(5,81,5)[:,ix].reshape(5,-1)
    else:
        p=LATER[group-3]
        with np.load(ROOT/f'e1151/{p}_{fit}.npz') as z:
            signal,lc=z['signals'],z['actions']@BITS
            np.testing.assert_array_equal(metrics[lc,ids],z['metrics'])
        with np.load(ROOT/f'e1139/{p}_{fit}.npz') as z:
            take=np.flatnonzero(z['arm']=='N')
            np.testing.assert_array_equal(z['setting'][take],QS)
            nc=z['actions'][take]@BITS
            np.testing.assert_array_equal(metrics[nc,ids],base.REF.metrics(z['trace'][take]))
            np.testing.assert_array_equal(metrics[0],base.REF.metrics(z['trace'][0]))
    codes=np.zeros((len(SEEDS),len(QS),len(ids)),np.int64)
    actual=np.zeros_like(lc)
    for j in range(6):
        levels=pct(level[j],state[j])
        mixed=(levels[actual,ids]+pct(history[j],signal[:,:,j]))/2
        actual=actual+BITS[j]*(mixed<=real[:,j,None])
        mix=(levels[codes,ids]+noise[:,None,j,:])/2
        codes+=BITS[j]*(mix<=cuts[:,:,j,None])
    np.testing.assert_array_equal(lc,actual)
    panel=np.concatenate([metrics[0,None],metrics[nc,ids],metrics[lc,ids],metrics[codes,ids].reshape(-1,len(ids),4)])
    save(f'run_{group}_{fit}',day=days,digest=digest,codes=codes,n=nc,l=lc,state=state,
         library=metrics,panel=panel.reshape(-1,len(days),5,4).mean(2))
    print('완료',group,fit,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='calibrate':
        calibration()
    else:
        run(*map(int,sys.argv[1:]))
