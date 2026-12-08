"""Compare zone allocations at equal air volume using the two frozen evaluators."""
import argparse
import os
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'e30'))
from surrogate_dw import features

ROOT = Path('/home/jio/fcsrl_src/results')
OUT = Path(os.getenv('E1325_OUT', ROOT/'e1325'))
COMMANDS = ('logged','uniform','keep5')
EVALUATORS = ('tree','anchored')


def allocate(air, ratio):
    uniform = air*ratio
    budget = uniform.sum(axis=-1)
    last = np.minimum(air[...,4],budget)
    front = air[...,:4].sum(axis=-1)
    factor = np.divide(budget-last,front,out=np.zeros_like(front),where=front>0)
    keep = np.concatenate([air[...,:4]*factor[...,None],last[...,None]],axis=-1)
    return uniform,keep


def rollout(bank, hi, state, exo, air, previous, oxygen=None):
    steps = []
    for h in range(4):
        x = features(state,exo[:,h],air[:,h],previous)
        state = np.clip(state + np.column_stack([m.predict(x) for m in bank]),0,hi)
        if oxygen is not None:
            state[:,4] = oxygen[:,h]
        steps.append(state)
        previous = air[:,h]
    return np.stack(steps,axis=1)


def run():
    OUT.mkdir(exist_ok=True)
    if any(OUT.iterdir()):
        raise FileExistsError(OUT)
    with np.load(ROOT/'e1287/inputs.npz') as z:
        dates, state, exo, zone, ratio = [z[k] for k in ('days','state','exo','zone','ratio')]
    rows, magnitudes = [], []
    for fold in range(3):
        banks,hi = joblib.load(ROOT/f'e1322/models{fold}.joblib')
        old = np.load(ROOT/f'e1324/fold{fold}.npz')
        test = old['dates']
        ids = np.array([np.flatnonzero(dates==day).item() for day in test])
        d = np.repeat(ids,89)
        t = np.tile(np.arange(3,92),len(test))
        k = t[:,None]+np.arange(4)
        initial = state[d,t]
        env, logged, prior = exo[d[:,None],k], zone[d[:,None],k], zone[d,t-1]
        uniform,keep = allocate(logged,ratio[d].mean(1)[:,None,None])
        assert np.min(keep)>=0
        np.testing.assert_allclose(uniform.sum(-1),keep.sum(-1),atol=1e-10,rtol=0)
        args = banks[1],hi,initial,env
        reference = rollout(*args,np.repeat(prior[:,None],4,axis=1),prior)
        shape = (len(test),89,4,5)
        np.testing.assert_array_equal(reference.reshape(shape),old['reference'])
        flows = np.stack([a.reshape(shape) for a in (logged,uniform,keep)])
        paths = []
        for i,air in enumerate((logged,uniform,keep)):
            tree = rollout(*args,air,prior)
            correction = tree[...,4]-reference[...,4]
            anchored = rollout(*args,air,prior,np.maximum(0,initial[:,4:5]+correction))
            pair = np.stack([tree.reshape(shape),anchored.reshape(shape)])
            if i==0:
                np.testing.assert_array_equal(pair,old['pred'][[0,2]])
            paths.append(pair)
        paths = np.stack(paths)
        np.savez_compressed(OUT/f'fold{fold}.npz',dates=test,ratio=ratio[ids].mean(1),air=flows,
                            paths=paths,commands=COMMANDS,evaluators=EVALUATORS)
        for c,command in enumerate(COMMANDS):
            volume = .25*flows[c].sum(axis=(-2,-1))
            for j,evaluator in enumerate(EVALUATORS):
                z = paths[c,j]
                ammonia = 15*(z[...,0]>4).sum(-1)
                oxygen = 15*(z[...,2:].max(-1)>2).sum(-1)
                for i,day in enumerate(test):
                    rows.append((day,fold,command,evaluator,volume[i].mean(),ammonia[i].mean(),oxygen[i].mean()))
        for c,b in ((1,0),(2,0),(2,1)):
            delta = paths[c,0,:,:,3,4]-paths[b,0,:,:,3,4]
            for day,v in zip(test,delta):
                a = abs(v)
                magnitudes.append((day,fold,COMMANDS[c],COMMANDS[b],(a==0).sum(),((a>0)&(a<=.5)).sum(),
                                   (a>.5).sum(),a.mean(),a.max(),(v<0).sum(),(v>0).sum()))
    daily = pd.DataFrame(rows,columns='date fold command evaluator volume nh4_minutes do_minutes'.split())
    daily.to_csv(OUT/'daily.csv',index=False)
    pd.DataFrame(magnitudes,columns='date fold command baseline zero small large mean_abs max_abs negative positive'.split()).to_csv(OUT/'magnitude.csv',index=False)
    rng=np.random.default_rng(0)
    starts=rng.integers(0,9,(3000,3,3))
    draws=(9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(3000,27)
    results=[]
    for ev in EVALUATORS:
        frame=daily[daily.evaluator==ev]
        for metric in ('volume','nh4_minutes','do_minutes'):
            x=frame.pivot(index='date',columns='command',values=metric)
            for c,b in (('uniform','logged'),('keep5','logged'),('keep5','uniform')):
                v=(x[c]-x[b]).values
                lo,up=np.quantile(v[draws].mean(1),[.025,.975])
                results.append((ev,metric,c,b,v.mean(),lo,up,(abs(v)>1e-10).sum()))
    contrasts=pd.DataFrame(results,columns='evaluator metric command baseline mean lo hi changed_days'.split())
    contrasts.to_csv(OUT/'contrasts.csv',index=False)
    print(contrasts.to_string(index=False))


def smoke():
    air = np.array([[1.,2,3,4,10],[0,0,0,0,10],[0,0,0,0,0]])
    u,k = allocate(air,.75)
    np.testing.assert_array_equal(u.sum(-1),k.sum(-1))
    np.testing.assert_array_equal(k,[[.5,1,1.5,2,10],[0,0,0,0,7.5],[0,0,0,0,0]])
    class Change:
        def predict(self,x):
            return x[:,14]-x[:,19]
    cmd=np.ones((1,4,5))*1000
    cmd[0,:,0]=[2000,3000,1000,1000]
    p=rollout([Change()]*5,np.full(5,100.),np.full((1,5),4.),np.zeros((1,4,9)),cmd,np.full((1,5),1000.))
    np.testing.assert_array_equal(p[0,:,0],[5,6,4,4])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    smoke() if parser.parse_args().smoke else run()
