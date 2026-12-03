"""Re-evaluate three fixed comparisons using archived dynamics and controller weights."""
import argparse
from copy import copy
import hashlib
import os
from pathlib import Path
import sys

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e1131"))
import repeat as prev

ROOT, REF = prev.ROOT, prev.REF
OUT = Path(os.environ.get("E1132_OUT", ROOT/"e1132"))
DEPTH = (1,2,3,4,5,7,10)


def dynamics(env, fit):
    if fit == 198:
        return REF.load_dynamics(env,fit)
    path = ROOT/f"e1131/model_{fit}/surrogate.pkl"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(ROOT/f"e1131/dev_{fit}.npz") as z:
        assert digest == z["sha256"].item()
    wrapper = copy(env)
    wrapper.dyn = type(env.dyn)(path)
    REF.evaluation.reuse_identical_predictions(wrapper)
    return wrapper.dyn,digest


def uniform(env, fb, floor, days):
    episodes = [(d,m) for d in days for m in range(5)]
    env.reset(episodes*len(DEPTH))
    trace = []
    scale = np.repeat(1-np.array(DEPTH)/100, len(episodes))
    for t in range(95):
        _, values = REF.T.p.advance(env,fb,scale if 12<=t<84 else 1.,floor)
        trace.append(values.reshape(len(DEPTH),len(episodes),3))
    return np.stack(trace,axis=2)


def branches(original, model, fb, floor, days, states):
    episodes = [(d,m) for d in days for m in range(5)]
    n=len(episodes)
    obs=original.reset(episodes*2)
    effect=np.zeros((n,7,95))
    for stage in range(7):
        start=12*stage
        assert original.t==start
        np.testing.assert_array_equal(obs[:n],states[:,stage,:11])
        branch=copy(original)
        branch.dyn=model
        for step in range(start,95):
            scale=np.repeat([.9,1.],n) if step<start+12 else 1.
            _,values=REF.T.p.advance(branch,fb,scale,floor)
            effect[:,stage,step]=values[:n,1]-values[n:,1]
        assert original.t==start
        if stage<6:
            for _ in range(12):
                obs,_=REF.T.p.advance(original,fb,1.,floor)
    return effect


def run(fit):
    _,_,env,floor=REF.T.base.world("raw")
    dyn,digest=dynamics(env,fit)
    REF.evaluation.reuse_identical_predictions(env)
    runner=copy(env)
    runner.dyn=dyn
    fb=joblib.load(ROOT/'e225/feedback.joblib')
    with np.load(REF.OUT/'calibration.npz') as z:
        ref=dict(z)
    with np.load(prev.old.OUT/'cutoffs.npz') as z:
        cut=dict(z)
    payload={}
    for period,source in [('train',ROOT/'e1112/train.npz'),('held',REF.SOURCE/'held.npz'),('dev_raw',REF.SOURCE/'dev_raw.npz')]:
        with np.load(source) as z:
            days=z['day']
            if period=='dev_raw':
                states=z['state']
        payload[period+'_days']=days
        episodes=[(d,m) for d in days for m in range(5)]
        rules=[('B',0,False),('N',25,True)]
        trace,_=prev.old.replay_rules(runner,floor,fb,runner.reset(episodes*2),rules,{},ref,cut,{},len(episodes))
        payload[period+'_trace']=trace
        if fit==198:
            reference=ROOT/'e1129/train_198.npz' if period=='train' else ROOT/f'e1121/{period}_198.npz'
            with np.load(reference) as z:
                idx=1 if period=='train' else np.flatnonzero((z['arm']=='N')&(z['q']==25)&z['last']).item()
                np.testing.assert_array_equal(trace,z['trace'][[0,idx]])
        elif period=='dev_raw':
            with np.load(ROOT/f'e1131/dev_{fit}.npz') as z:
                n25=np.flatnonzero((z['arm']=='N')&(z['q']==25)).item()
                np.testing.assert_array_equal(trace,z['trace'][[0,n25]])
    payload['u']=uniform(runner,fb,floor,days)
    payload['effect']=branches(env,dyn,fb,floor,days,states)
    if fit==198:
        with np.load(ROOT/'e1113/dev_raw_198.npz') as z:
            np.testing.assert_array_equal(z['trace'],payload['effect'])
        with np.load(ROOT/'e1125/dev_raw_198.npz') as z:
            np.testing.assert_array_equal(z['trace'][(z['arm']=='U')&z['last']],payload['u'])
    assert all(np.isfinite(v).all() for k,v in payload.items() if not k.endswith('days'))
    OUT.mkdir(parents=True,exist_ok=True)
    tmp=OUT/f'fit_{fit}.part.npz'
    np.savez_compressed(tmp,fit=fit,digest=digest,**payload)
    tmp.replace(OUT/f'fit_{fit}.npz')
    print(fit,'three periods, uniform depth and common-state branches verified',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('fit',type=int,choices=(198,*prev.SEEDS))
    run(p.parse_args().fit)
