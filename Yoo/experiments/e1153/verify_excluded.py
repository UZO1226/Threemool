"""Audit excluded dates, raw decisions, schedule outcomes and paired intervals."""
import hashlib
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from excluded import RAW,ROOT,PREP,TABLES,QS,FITS,forecast,base,model_path,load_model

LIMIT=np.array([.05,1860/432,720/432])


def audit_models():
    source=pd.read_pickle(PREP/'data.pkl')
    fields=['nh4','no3','do1','do2','do3']
    for fold in range(3):
        days,_,train,held=forecast.split(fold)
        expected=np.setdiff1d(source['days']['train'],days[held])
        assert len(expected)==81 and len(set(expected)&set(days[held]))==0
        bounds=np.max([source['data'].loc[d,fields].max().to_numpy() for d in expected],axis=0)*1.1
        values=[]
        for seed in base.OLD:
            path=model_path(fold,seed)
            with np.load(RAW/f'fit_{fold}_{seed}.npz') as z:
                np.testing.assert_array_equal(z['fit_days'],expected)
                np.testing.assert_array_equal(z['held'],days[held])
                np.testing.assert_array_equal(z['cal_days'],days[train])
                assert z['digest'].item()==hashlib.sha256(path.read_bytes()).hexdigest()
                values.append(z['signal'])
            with path.open('rb') as f:
                model=pickle.load(f)
            assert len(model['models'])==5 and all(len(x)==5 for x in model['models'])
            np.testing.assert_array_equal(model['hi'],bounds)
        with np.load(ROOT/'e1112/train.npz') as original,np.load(RAW/f'cal_{fold}.npz') as ref:
            level=original['state'][:,1:,0].reshape(81,4,6)[train].reshape(-1,6).T
            look=np.mean(values,axis=0)
            for j,(n,l) in enumerate(zip(level,look)):
                np.testing.assert_array_equal(np.sort(l),ref['history'][j])
                np.testing.assert_array_equal(np.sort(n),ref['level'][j])
                a=np.stack((n,l))
                ranks=(2*(a[:,:,None]>a[:,None,:]).sum(-1)+(a[:,:,None]==a[:,None,:]).sum(-1))/(2*a.shape[1])
                np.testing.assert_allclose(np.percentile(ranks.mean(0),QS),ref['cuts'][:,j],atol=1e-15,rtol=0)


def trajectories():
    fits=[]
    for fit in FITS:
        blocks=[]
        with np.load(ROOT/f'e1143/fit_{fit}.npz') as lib,np.load(ROOT/f'e1144/controls_{fit}.npz') as n:
            library=lib['metrics']
            ctrl=n['curves']
            for j,held in enumerate(np.array_split(np.arange(81),3)):
                positions=(held[:,None]*5+np.arange(5)).ravel()
                arms=[ctrl[j][:,held].mean(2)]
                for path in (ROOT/f'e1152/eval_{fit}_{j}.npz',RAW/f'eval_{fit}_{j}.npz'):
                    with np.load(path) as z:
                        values=library[z['codes'],positions]
                        np.testing.assert_array_equal(z['day'],lib['day'][held])
                        np.testing.assert_array_equal(z['metrics'],values)
                        arms.append(values.reshape(5,27,5,4).mean(2))
                blocks.append(np.concatenate(arms))
        fits.append(np.concatenate(blocks,axis=1))
    return np.mean(fits,axis=0)


def check_decisions():
    env,floor,fb=base.setup()
    env.dyn,_=base.previous.dynamics(env,FITS[0])
    for fold in range(3):
        with np.load(RAW/f'eval_{FITS[0]}_{fold}.npz') as z,np.load(RAW/f'cal_{fold}.npz') as ref:
            states=env.reset([(d,m) for d in z['day'] for m in range(5)]*5)
            cal=forecast.Calendar(env,ref['train'])
            models=[load_model(env,fold,k) for k in base.OLD]
            codes=z['codes']
            signal=z['signals']
            for t in range(95):
                j=t//12-1
                if 0<=j<6 and t%12==0:
                    def pct(x,v):
                        return (np.searchsorted(v,x,'right')+np.searchsorted(v,x,'left'))/(2*len(v))
                    total=(pct(states[:,0].reshape(codes.shape),ref['level'][j])+pct(signal[:,:,j],ref['history'][j]))/2
                    np.testing.assert_array_equal(total<=ref['cuts'][:,j,None],(codes&(1<<j))!=0)
                    if j in (1,4):
                        ids=np.array([1,150,336])
                        fork=base.scenario(env,ids)
                        fork.x['frac'][:,t:]=env.x['frac'][ids,t-1:t]
                        for c in forecast.masked.FIELDS:
                            fork.x['exo'][:,t+1:,c]=env.x['exo'][ids,t:t+1,c]
                        fork.x['exo'][:,t+1:,2:4]=cal.means[t+1:,2:4]
                        pred=base.forecast(fork,np.arange(3),models,fb,floor)[1]
                        np.testing.assert_allclose(pred,signal[:,:,j].ravel()[ids],rtol=0,atol=1e-11)
                factor=np.where(codes.ravel()&(1<<j),.9,1.) if 0<=j<6 else 1.
                states,_=base.advance(env,fb,factor,floor)


def best(d):
    left=np.concatenate([np.zeros((len(d),1,4)),d[:,:-1]],axis=1)
    step=d-left
    trials=[np.zeros(d.shape[:2]),np.ones(d.shape[:2])]
    for k,limit in enumerate(LIMIT,1):
        trials.append(np.divide(limit-left[:,:,k],step[:,:,k],out=np.full(d.shape[:2],-1.),where=step[:,:,k]!=0))
    feasible=[]
    for t in trials:
        x=left+t[:,:,None]*step
        allow=(t>=0)&(t<=1)&(x[:,:,1:]<=LIMIT+1e-13).all(-1)
        feasible.append(np.where(allow,x[:,:,0],-np.inf))
    return np.max(feasible,axis=(0,2))


def verify():
    audit_models()
    panel=trajectories()
    table=pd.read_csv(TABLES/'capacity.csv',dtype={'block':str}).set_index(['block','arm'])
    earlier=pd.read_csv(Path(__file__).resolve().parents[1]/'e1152/capacity.csv',dtype={'block':str}).set_index(['block','arm'])
    matched=pd.read_csv(TABLES/'matched.csv',dtype={'block':str}).set_index(['block','budget','metric'])
    for name,idx in [('all',np.arange(81)),*[(str(i+1),v) for i,v in enumerate(np.array_split(np.arange(81),3))]]:
        n=len(idx)
        rng=np.random.default_rng(1121)
        draws=[idx]
        for _ in range(399):
            v=[(s+i)%n for s in rng.integers(n,size=(n+3)//4) for i in range(4)][:n]
            draws.append(idx[v])
        means=np.stack([panel[:,ix].mean(1) for ix in draws])
        delta=means-means[:,:1]
        delta[:,:,0]=-100*delta[:,:,0]/means[:,:1,0]
        caps={k:best(delta[:,1+5*i:6+5*i]) for i,k in enumerate(('N','old','excluded'))}
        for b in ('N','old'):
            caps['excluded-'+b]=caps['excluded']-caps[b]
        for key,prior in [('old','L'),('N','N')]:
            np.testing.assert_allclose(table.loc[(name,key)].to_numpy(),earlier.loc[(name,prior)].to_numpy(),atol=1e-12)
        for budget in (1.,1.5):
            diffs=[]
            for sample in delta:
                pts=[]
                for i in (0,2):
                    curve=np.vstack((np.zeros(4),sample[1+5*i:6+5*i]))
                    found=np.flatnonzero(curve[:,0]>=budget)
                    if not found.size:
                        pts.append(np.full(3,np.nan))
                        continue
                    q=found[0]
                    a,b=curve[q-1],curve[q]
                    pts.append(a[1:]+(b[1:]-a[1:])*(budget-a[0])/(b[0]-a[0]))
                diffs.append(pts[0]-pts[1])
            for m,x in zip(('nh','nh_minutes','do_minutes'),np.asarray(diffs).T):
                boot=x[1:][np.isfinite(x[1:])]
                ci=np.percentile(boot,[2.5,97.5]) if len(boot) else [np.nan,np.nan]
                np.testing.assert_allclose(matched.loc[(name,budget,m)].to_numpy(),[x[0],*ci,len(boot)],atol=1e-10,equal_nan=True)
        for key,d in caps.items():
            np.testing.assert_allclose(table.loc[(name,key)].to_numpy(),[d[0],*np.percentile(d[1:],[2.5,97.5]),399],atol=1e-10)
    val=table.loc[('all','excluded-N')]
    assert json.loads((TABLES/'verdict.json').read_text())['passed']==bool(val.point>0 and val.lo>0)
    check_decisions()
    print('24 training manifests and model bounds, 90 thresholds, 24 evaluation blocks, 20 capacity rows, 24 matched contrasts, 18 branch scores and verdict verified')


if __name__=='__main__':
    verify()
