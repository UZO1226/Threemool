"""Evaluate the feedback blend with calibration disjoint from each date block."""
import os
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1145'))
import forecast
base=forecast.base
ROOT=forecast.ROOT
RAW=Path(os.getenv('E1152_OUT',ROOT/'e1152'))
TABLES=Path(os.getenv('E1152_TABLES',HERE))
FITS=forecast.FITS
QS=forecast.QS
BITS=1 << np.arange(6)


def save(name,**data):
    RAW.mkdir(exist_ok=True,parents=True)
    tmp=RAW/(name+'.part.npz')
    np.savez_compressed(tmp,**data)
    tmp.replace(RAW/(name+'.npz'))


def calibrate():
    for fold in range(3):
        days,_,train,held=forecast.split(fold)
        with np.load(ROOT/'e1112/train.npz') as z:
            level=z['state'][:,1:,0].reshape(81,4,6)[train].reshape(-1,6).T
        samples=[]
        for fit in base.OLD:
            with np.load(ROOT/f'e1145/cal_{fit}_{fold}.npz') as z:
                np.testing.assert_array_equal(z['train'],days[train])
                np.testing.assert_array_equal(z['held'],days[held])
                samples.append(z['scores'][:,list(z['modes']).index('persist')])
        look=np.mean(samples,axis=0)
        assert look.shape==level.shape==(6,216)
        h,n=np.sort(look,axis=-1),np.sort(level,axis=-1)
        blend=np.array([(base.REF.percentile(h[j],look[j])+base.REF.percentile(n[j],level[j]))/2 for j in range(6)])
        save(f'cal_{fold}',history=h,level=n,cuts=np.quantile(blend,QS/100,axis=1),train=days[train],held=days[held])


def run(fit):
    env,floor,fb=base.setup()
    models=[base.REF.load_dynamics(env,k)[0] for k in base.OLD]
    env.dyn,digest=base.previous.dynamics(env,fit)
    with np.load(ROOT/f'e1143/fit_{fit}.npz') as z:
        library=z['metrics']
        assert z['digest'].item()==digest
    for fold in range(3):
        days,_,train,held=forecast.split(fold)
        cal=forecast.Calendar(env,days[train])
        with np.load(RAW/f'cal_{fold}.npz') as z:
            np.testing.assert_array_equal(z['held'],days[held])
            n,h,cuts=z['level'],z['history'],z['cuts']
        with np.load(ROOT/f'e1145/eval_{fit}_{fold}_persist.npz') as z:
            np.testing.assert_array_equal(z['day'],days[held])
            assert z['digest'].item()==digest
            prior=z['codes']
            cached=z['scores']
        episodes=[(d,m) for d in days[held] for m in range(5)]
        size=len(episodes)
        obs=env.reset(episodes*len(QS))
        codes=np.zeros((len(QS),size),int)
        episode=np.tile(np.arange(size),len(QS))
        trace=np.empty((len(QS),size,95,3))
        signals=np.empty((len(QS),size,6))
        hits=[]
        for t in range(95):
            j=t//12-1
            if 0<=j<6 and t%12==0:
                # A fixed episode and identical preceding actions determine the entire state.
                key=episode*(1<<6)+codes.ravel()
                _,ids,inv=np.unique(key,return_index=True,return_inverse=True)
                ep=episode[ids]
                matches=(prior[:,ep] % (1<<j))==codes.ravel()[ids]
                hit=matches.any(axis=0)
                value=np.empty(len(ids))
                value[hit]=cached[matches[:,hit].argmax(0),ep[hit],j]
                if (~hit).any():
                    value[~hit]=forecast.masked.daily_score(env,ids[~hit],'persist',cal,models,fb,floor)
                if fit==FITS[0] and fold==0 and j in (0,3) and hit.any():
                    k=np.flatnonzero(hit)[:2]
                    direct=forecast.masked.daily_score(env,ids[k],'persist',cal,models,fb,floor)
                    np.testing.assert_allclose(value[k],direct,rtol=0,atol=1e-12)
                look=value[inv].reshape(codes.shape)
                signals[:,:,j]=look
                mixed=(base.REF.percentile(n[j],obs[:,0]).reshape(codes.shape)+base.REF.percentile(h[j],look))/2
                codes+=(mixed<=cuts[:,j,None])*(1<<j)
                hits.append([int(hit.sum()),int((~hit).sum())])
            scale=np.where(codes.ravel()&(1<<j),.9,1.) if 0<=j<6 else 1.
            obs,values=base.advance(env,fb,scale,floor)
            trace[:,:,t]=values.reshape(len(QS),size,3)
        metrics=base.REF.metrics(trace)
        rows=(held[:,None]*5+np.arange(5)).ravel()
        np.testing.assert_array_equal(metrics,library[codes,rows])
        save(f'eval_{fit}_{fold}',metrics=metrics,codes=codes,signals=signals,
             day=days[held],digest=digest,cache_counts=hits)
        print('verified',fit,'fold',fold,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='calibrate':
        calibrate()
    else:
        fit=int(sys.argv[1])
        assert fit in FITS
        run(fit)
