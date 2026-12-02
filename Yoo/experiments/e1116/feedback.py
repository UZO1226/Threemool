"""Evaluate frozen FCSRL scores on the trajectories induced by their own cuts."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import sys

import joblib
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1113'))
from refit_paths import CONDITIONS, FITS, ROOT, SOURCE, T, evaluation, load_dynamics
from fit import scores

OUT=ROOT/'e1116'
ARMS=('nh4','head','feasibility')
BUDGETS=(.25,.5)
RULES=[(arm,q) for arm in ARMS for q in BUDGETS]


def bank():
    models={}
    for arm in ARMS[1:]:
        series=[]
        for seed in range(32):
            a=T.new('full',seed)
            ck=torch.load(ROOT/f'e1111/seed{seed}/{arm}_2880.pt',weights_only=True,map_location='cpu')
            for key in ck:
                getattr(a,key).load_state_dict(ck[key])
            series.append(SimpleNamespace(**{key:getattr(a,key) for key in
                          ('encoder','feasi_head','obs_normalizer','bucket_low','bucket_high','n_buckets')}))
        models[arm]=series
    return models


def signals(models,state):
    x=state.reshape(-1,1,13)
    outputs=[]
    for a in models:
        pred=scores(a,x)[:,0]
        outputs.append(pred[:,0]-pred[:,1])
    return np.column_stack(outputs)


def percentile(sorted_train,values):
    return (np.searchsorted(sorted_train,values,'left')+
            np.searchsorted(sorted_train,values,'right'))/(2*len(sorted_train))


def decision_score(arm,x,signal,reference,j):
    nh=percentile(reference['nh4'][j],x[:,0])
    if arm=='nh4':return nh
    ranks=[percentile(train,signal[:,k]) for k,train in enumerate(reference[arm][j])]
    return (nh+np.mean(ranks,axis=0))/2


def calibrate():
    OUT.mkdir(exist_ok=True)
    models=bank()
    with np.load(ROOT/'e1112/train.npz') as z:
        days=z['day']; x=z['state'][:,1:];assert x.shape==(324,6,13) and len(days)==81
    ref={'nh4':np.sort(x[:,:,0].T,axis=-1)}
    sigs={}
    for arm in ARMS[1:]:
        sigs[arm]=signals(models[arm],x).reshape(324,6,32)
        ref[arm]=np.sort(sigs[arm].transpose(1,2,0),axis=-1)
    cutoffs=[]
    for arm,q in RULES:
        cutoffs.append([np.quantile(decision_score(arm,x[:,j],None if arm=='nh4' else sigs[arm][:,j],ref,j),q)
                        for j in range(6)])
    np.savez_compressed(OUT/'calibration.npz',**ref,cutoffs=cutoffs,day=days)


def metrics(trace):
    air,nh,do=np.moveaxis(trace,-1,0)
    return np.stack([air.sum(-1)*.25,nh.mean(-1),(nh>4).sum(-1)*15,(do>2).sum(-1)*15],axis=-1)


def evaluate(seed,cond,smoke=False):
    _,_,env,floor=T.base.world('raw')
    env.dyn,digest=load_dynamics(env,seed)
    fb=joblib.load(ROOT/'e225/feedback.joblib')
    models=bank()
    with np.load(OUT/'calibration.npz') as z:ref=dict(z)
    with np.load(SOURCE/f'{cond}.npz') as z:
        days=z['day'][:2] if smoke else z['day']
        old_state=z['state'][:5*len(days)]
    assert not set(days)&set(ref['day'])
    episodes=[(d,m) for d in days for m in range(5)]
    n=len(episodes)
    # 0 neutral, 1:7 single cuts, 7:13 fixed schedule, 13:19 feedback.
    obs=env.reset(episodes*19)
    history=[obs[:,0].copy() for _ in range(4)]
    trace=np.empty((19,n,95,3))
    actions=np.zeros((19,n,7),bool)
    for j in range(7):
        x=np.column_stack([obs,obs[:,0]-history[-1],obs[:,0]-history[0]]).reshape(19,n,13)
        if seed==0: np.testing.assert_array_equal(x[0],old_state[:,j])
        if j:
            actions[j,:,j]=True
            for arm_i,arm in enumerate(ARMS):
                i=2*arm_i
                rows=[0,13+i,14+i]
                obs_batch=x[rows].reshape(3*n,13)
                sig=None if arm=='nh4' else signals(models[arm],obs_batch)
                if seed==0 and sig is not None:
                    for k in (0,31):
                        with np.load(ROOT/f'e1111/seed{k}/{arm}.npz') as old:
                            pred=old[cond][0,:n,j]
                        np.testing.assert_allclose(sig[:n,k],pred[:,0]-pred[:,1],atol=3e-5,rtol=1e-5)
                priorities=decision_score(arm,obs_batch,sig,ref,j-1).reshape(3,n)
                for b in range(2):
                    idx=i+b
                    cutoff=ref['cutoffs'][idx,j-1]
                    actions[7+idx,:,j]=priorities[0]<=cutoff
                    actions[13+idx,:,j]=priorities[1+b]<=cutoff
        for t in range(12*j,95 if j==6 else 12*j+12):
            scale=np.where(actions[:,:,j].ravel(),.9,1.) if t<84 else 1.
            history=[*history[1:],obs[:,0].copy()]
            obs,v=T.p.advance(env,fb,scale,floor)
            trace[:,:,t]=v.reshape(19,n,3)
    with np.load(ROOT/f'e1115/{cond}_{seed}.npz') as old:
        np.testing.assert_allclose(trace[0,:,:,0],old['air'][1,:n,0],rtol=0,atol=1e-9)
        if seed==0:
            np.testing.assert_allclose(trace[1:7,:,:,0],old['air'][0,:n,1:].transpose(1,0,2),rtol=0,atol=1e-9)
    if seed==0:
        with np.load(SOURCE/f'{cond}.npz') as old:
            np.testing.assert_allclose(trace[:7,:,:,1],old['trace'][[7,1,2,3,4,5,6],:n],rtol=0,atol=1e-9)
    result=metrics(trace)
    # When the neutral-planned and feedback schedules coincide, so do their paths.
    for k in range(6):
        same=np.all(actions[7+k]==actions[13+k],axis=-1)
        np.testing.assert_array_equal(trace[7+k,same],trace[13+k,same])
    assert np.isfinite(result).all()
    if not smoke:
        tmp=OUT/f'{cond}_{seed}.part.npz'
        np.savez_compressed(tmp,day=days,member=np.arange(5),fit=seed,digest=digest,
                            actions=actions,trace=trace,metrics=result)
        tmp.replace(OUT/f'{cond}_{seed}.npz')
    print(cond,seed,n,'complete',flush=True)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('mode',choices=['calibrate','smoke','run'])
    ap.add_argument('seed',type=int,choices=FITS,nargs='?',default=0)
    args=ap.parse_args()
    if args.mode=='calibrate':calibrate()
    else:
        for c in CONDITIONS:evaluate(args.seed,c,args.mode=='smoke')
