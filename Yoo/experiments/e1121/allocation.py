"""Stage allocation on the calibration dates and frozen closed-loop operating curves."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import joblib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e1116'))
import feedback as base

OUT = Path(os.environ.get('E1121_OUT', base.ROOT / 'e1121'))
FITS = base.FITS
QUANTILES = (20, 25, 35, 50, 60)
ARMS = {'N': 'nh4', 'M': 'nh4', 'H': 'head', 'F': 'feasibility'}


def start(fit, dates, members, rules):
    _, _, env, floor = base.T.base.world('raw')
    env.dyn, digest = base.load_dynamics(env, fit)
    controller = joblib.load(base.ROOT / 'e225/feedback.joblib')
    episodes = [(d, m) for d in dates for m in members]
    obs = env.reset(episodes * rules)
    return env, floor, digest, controller, obs


def train(fit, smoke):
    with np.load(base.ROOT / 'e1112/train.npz') as src:
        dates = src['day'][:2] if smoke else src['day']
        members = src['member']
    n = len(dates) * len(members)
    env, floor, digest, fb, obs = start(fit, dates, members, 7)
    trace = np.empty((7, n, 95, 3))
    for t in range(95):
        cut = (np.arange(7) == t//12) & (t >= 12) & (t < 84)
        _, v = base.T.p.advance(env, fb, np.repeat(np.where(cut, .9, 1.), n), floor)
        trace[:, :, t] = v.reshape(7, n, 3)
    if fit == 0:
        with np.load(base.ROOT / 'e1112/train.npz') as src:
            np.testing.assert_array_equal(trace[:,:,:,1], src['trace'][[7,1,2,3,4,5,6],:n])
    assert np.isfinite(trace).all()
    if not smoke:
        np.savez_compressed(OUT/f'train_{fit}.npz', day=dates, fit=fit, digest=digest,
                            member=members, metrics=base.metrics(trace))
    print('train',fit,n,flush=True)


def choose():
    all_metrics=[]
    for fit in FITS:
        with np.load(OUT/f'train_{fit}.npz') as z:
            value=z['metrics']
            assert value.shape==(7,324,4)
            all_metrics.append(value)
    v=np.mean(all_metrics,axis=(0,2))
    saving=100*(1-v[1:,0]/v[0,0])
    nh=v[1:,1]-v[0,1]
    ratio=np.divide(nh,saving,out=np.full(6,np.nan),where=saving>0)
    stage=0
    if np.isfinite(ratio).all() and ratio.max()>max(0.,2*ratio.min()):
        stage=int(np.argmax(ratio))+1
    return dict(stage=stage,air_pct=saving.tolist(),nh=nh.tolist(),
                nh_per_pct=[float(x) if np.isfinite(x) else None for x in ratio])


def calibrate():
    models=base.bank()
    with np.load(base.OUT/'calibration.npz') as z: ref=dict(z)
    with np.load(base.ROOT/'e1112/train.npz') as z:
        x=z['state'][:,1:]
        np.testing.assert_array_equal(ref['day'],z['day'])
    cutoffs={}
    for arm in base.ARMS:
        sig=None if arm=='nh4' else base.signals(models[arm],x).reshape(324,6,32)
        priorities=np.column_stack([base.decision_score(arm,x[:,j],None if sig is None else sig[:,j],ref,j)
                                    for j in range(6)])
        cutoffs[arm]=np.quantile(priorities,np.array(QUANTILES)/100,axis=0)
        for q in (25,50):
            np.testing.assert_array_equal(cutoffs[arm][QUANTILES.index(q)],
                                          ref['cutoffs'][base.RULES.index((arm,q/100))])
    np.savez(OUT/'cutoffs.npz', **cutoffs)


def replay_rules(env,floor,fb,obs,rules,models,ref,cutoffs,config,n):
    history=[obs[:,0].copy() for _ in range(4)]
    trace=np.empty((len(rules),n,95,3))
    actions=np.zeros((len(rules),n,7),bool)
    for j in range(7):
        if j:
            x=np.column_stack([obs,obs[:,0]-history[-1],obs[:,0]-history[0]]).reshape(len(rules),n,13)
            for arm in sorted({ARMS[a] for a, _, _ in rules if a in ARMS}):
                ids=[i for i,(a,q,last) in enumerate(rules) if ARMS.get(a)==arm
                     and (last or j!=6) and (a!='M' or j!=config['stage'])]
                if not ids: continue
                batch=x[ids].reshape(-1,13)
                unique,inv=np.unique(batch,axis=0,return_inverse=True)
                sig=None if arm=='nh4' else base.signals(models[arm],unique)
                scores=base.decision_score(arm,unique,sig,ref,j-1)[inv].reshape(len(ids),n)
                for i,s in zip(ids,scores):
                    actions[i,:,j]=s<=cutoffs[arm][QUANTILES.index(rules[i][1]),j-1]
        for t in range(12*j,95 if j==6 else 12*(j+1)):
            scale=np.where(actions[:,:,j].ravel(),.9,1.) if t<84 else 1.
            history=[*history[1:],obs[:,0].copy()]
            obs,val=base.T.p.advance(env,fb,scale,floor)
            trace[:,:,t]=val.reshape(len(rules),n,3)
    assert np.isfinite(trace).all()
    return trace,actions


def evaluate(fit,smoke):
    config=json.loads((HERE/'mask.json').read_text())
    assert choose()==config
    rules=[('B',0,False)]+[(a,q,last) for a in ARMS for q in QUANTILES for last in (True,False)]
    models=base.bank()
    with np.load(base.OUT/'calibration.npz') as z:ref=dict(z)
    with np.load(OUT/'cutoffs.npz') as z:cutoffs=dict(z)
    for cond in base.CONDITIONS:
        with np.load(base.SOURCE/f'{cond}.npz') as z:dates=z['day'][:2] if smoke else z['day']
        assert not set(dates)&set(ref['day'])
        n=len(dates)*5
        env,floor,digest,fb,obs=start(fit,dates,range(5),len(rules))
        trace,actions=replay_rules(env,floor,fb,obs,rules,models,ref,cutoffs,config,n)
        with np.load(base.OUT/f'{cond}_{fit}.npz') as z:
            old=z['trace'];old_a=z['actions']
            assert digest==z['digest'].item()
            for i,(a,q,last) in enumerate(rules):
                if i and (a=='M' or not last or q not in (25,50)):continue
                k=0 if not i else 13+base.RULES.index((ARMS[a],q/100))
                np.testing.assert_array_equal(trace[i],old[k,:n])
                np.testing.assert_array_equal(actions[i],old_a[k,:n])
        if not smoke:
            np.savez_compressed(OUT/f'{cond}_{fit}.npz',day=dates,fit=fit,digest=digest,
                arm=[p[0] for p in rules],q=[p[1] for p in rules],last=[p[2] for p in rules],
                actions=actions,metrics=base.metrics(trace),trace=trace)
        print(cond,fit,n,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['train','choose','calibrate','eval'])
    p.add_argument('fit',type=int,nargs='?',default=0)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if args.mode=='train':train(args.fit,args.smoke)
    elif args.mode=='choose':print(json.dumps(choose(),indent=2))
    elif args.mode=='calibrate':calibrate()
    else:evaluate(args.fit,args.smoke)
