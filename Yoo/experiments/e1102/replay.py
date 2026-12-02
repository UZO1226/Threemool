"""Paired replay of identical actuators and logged 15-minute transitions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1096'))
from sweep import ROOT, T, evaluation

RULES=['t0.6','t0.3','111']
OUT=ROOT/'e1102'


def model_path(prefix,seed):
    original=ROOT/f'e139/main/prefix{prefix}/prepared'
    return (original if seed==0 else ROOT/f'e198/prefix{prefix}')/'surrogate.pkl'


def verify_inputs(train,dev):
    previous=[]
    for n in [108,148]:
        folder=ROOT/f'e139/main/prefix{n}/prepared'
        manifest=json.loads((folder/'manifest.json').read_text())
        tr=manifest['train']
        assert len(tr)==n and tr==sorted(set(tr)) and tr[-1]<min(manifest['val'])
        assert tr[:108]==list(train) and tr[-1]<='2021-09-30'
        assert len(set(tr)&set(dev))==(0 if n==108 else 34)
        if n==148:
            assert tr==previous+validation
        for file in ['surrogate.pkl','data.pkl']:
            assert hashlib.sha256((folder/file).read_bytes()).hexdigest()==manifest['hashes'][file]
        previous,validation=tr,manifest['val']


def forecast(dyn,rows,dates):
    predictions=[]
    for day in dates:
        row=rows[day]
        state,zone=row['state'],row['zone']
        previous=zone[np.maximum(np.arange(95)-1,0)]
        predictions.append([dyn.step(state[:-1],row['exo'][:-1],zone[:-1],previous,np.full(95,m))[:,0] for m in range(5)])
    return np.array(predictions)


def simulate(env,feedback,floor,dates,noise):
    daily=[(d,m) for d in dates for m in range(5)]
    env.reset(daily*3)
    n=len(daily)
    rule=np.repeat(np.arange(3),n)
    jitter=np.tile(noise.repeat(5,axis=0),(3,1))
    steps=[]
    for t in range(95):
        if t<84 and t%12==0:
            act=np.where(rule==2,1,np.where((t==0)|(env.state[:,0]<=np.where(rule==0,.6,.3)),0,2))
        scale=T.p.LEVELS[act,int(t%12>=6)]+jitter[:,t//12] if t<84 else 1.
        steps.append(T.p.advance(env,feedback,scale,floor)[1])
    return T.base.metrics(np.stack(steps,axis=1)).reshape(3,len(dates),5,4)


def check_archive(draw,split,dates,values):
    with np.load(ROOT/f'e1096/{split}_{draw}.npz') as z:
        idx=[list(z['names']).index(k) for k in RULES]
        selected=[list(z['day'][::5]).index(d) for d in dates]
        np.testing.assert_array_equal(z['member'].reshape(-1,5),np.tile(range(5),(len(z['day'])//5,1)))
        reference=z['metrics'][idx].reshape(3,-1,5,4)[:,selected]
        np.testing.assert_allclose(values,reference,rtol=0,atol=1e-7)


def run(prefix,seed,smoke=False):
    train,dev,env,floor=T.base.world('raw')
    verify_inputs(train,dev)
    path=model_path(prefix,seed)
    env.dyn=type(env.dyn)(path)
    evaluation.reuse_identical_predictions(env)
    left=list(train[81:]); right=list(dev)
    if smoke:
        left,right=left[:1],right[:1]
    dates=left+right
    feedback=joblib.load(ROOT/'e225/feedback.joblib')
    draws=[24401] if smoke else range(24401,24409)
    metrics=[]
    for draw in draws:
        noise=np.concatenate([T.p.timing.block_noise(draw,len(train))[81:81+len(left)],
                              T.p.timing.block_noise(draw,len(dev))[:len(right)]])
        values=simulate(env,feedback,floor,dates,noise)
        if prefix==108:
            if seed==0:check_archive(draw,'held',left,values[:,:len(left)])
            check_archive(draw,'dev_raw' if seed==0 else 'dev_refit',right,values[:,len(left):])
        metrics.append(values)
    pred=forecast(env.dyn,env.day_data,dates)
    truth=np.stack([env.day_data[d]['state'][1:,0] for d in dates])
    persistence=np.stack([env.day_data[d]['state'][:-1,0] for d in dates])
    assert pred.shape==(len(dates),5,95) and np.isfinite(pred).all() and np.isfinite(metrics).all()
    if not smoke:
        OUT.mkdir(exist_ok=True)
        dest=OUT/f'p{prefix}_s{seed}.npz'
        temp=dest.with_suffix('.part.npz')
        np.savez_compressed(temp,day=dates,draw=list(draws),rules=RULES,metrics=metrics,
                            measured=truth,persistence=persistence,forecast=pred,
                            model_sha=hashlib.sha256(path.read_bytes()).hexdigest())
        temp.replace(dest)
    print(prefix,seed,len(dates),len(metrics),'completed',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('prefix',type=int,choices=[108,148])
    parser.add_argument('seed',type=int,choices=[0,198])
    parser.add_argument('--smoke',action='store_true')
    a=parser.parse_args()
    run(a.prefix,a.seed,a.smoke)
