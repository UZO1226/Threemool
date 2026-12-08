"""Compare within-hour profiles with the same integrated flow in every zone."""
import argparse
import os
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'e30'))
from surrogate_dw import features

ROOT = Path('/home/jio/fcsrl_src/results')
OUT = Path(os.getenv('E1339_OUT', ROOT/'e1339'))
ARMS = ('hold','original','flat','reverse')
PAIRS = (('original','flat'),('original','reverse'),('flat','hold'),('original','hold'))
MODELS = ('tree','anchored')
SOURCES = ('raw','bounded')


def profiles(original, previous):
    hold = np.repeat(previous[:,None],4,axis=1)
    flat = np.repeat(original.mean(1,keepdims=True),4,axis=1)
    return np.stack([hold,original,flat,original[:,::-1]])


def rollout(models, upper, state, env, air, previous, oxygen=None):
    steps = []
    for h in range(4):
        x = features(state, env[:, h], air[:, h], previous)
        delta = np.column_stack([model.predict(x) for model in models])
        state = np.clip(state + delta, 0., upper)
        if oxygen is not None:
            state[:, 4] = oxygen[:, h]
        steps.append(state)
        previous = air[:, h]
    return np.stack(steps, axis=1)


def minutes(states):
    return np.stack(((states[..., 0] > 4).sum(-1),
                     (states[..., 2:].max(-1) > 2).sum(-1)), axis=-1) * 15


def smoke():
    x=np.arange(40.).reshape(2,4,5)
    h,o,f,r=profiles(x,x[:,0])
    np.testing.assert_array_equal(f[0,0],[7.5,8.5,9.5,10.5,11.5])
    np.testing.assert_array_equal(r[:,0],o[:,-1])
    np.testing.assert_array_equal(r.sum(1),f.sum(1))
    np.testing.assert_array_equal(h[:,3],x[:,0])


def run():
    OUT.mkdir(exist_ok=True)
    if any(OUT.iterdir()):
        raise FileExistsError(OUT)
    with np.load(ROOT/'e1287/inputs.npz') as src:
        order=src['days'].argsort()
        days,state,exo,flow=[src[k][order] for k in ('days','state','exo','zone')]
    rows=[]
    for fold in range(3):
        bank,upper=joblib.load(ROOT/f'e1322/models{fold}.joblib')
        with np.load(ROOT/f'e1338/fold{fold}.npz') as old:
            u=old['u']
            dates=old['dates']
            inputs=old['air'][[0,2]]
            expected=old['paths'][[0,2]]
        d=np.searchsorted(days,dates)
        np.testing.assert_array_equal(days[d],dates)
        previous=flow[d,u]
        initial=state[d,u+1]
        env=exo[d[:,None],u[:,None]+np.arange(1,5)]
        air=np.stack([profiles(x,previous) for x in inputs])
        reference=rollout(bank[1],upper,initial,env,air[0,0],previous)
        paths=[]
        for i,source in enumerate(SOURCES):
            branch=[]
            for j,arm in enumerate(ARMS):
                args=bank[1],upper,initial,env,air[i,j],previous
                tree=reference if arm=='hold' else rollout(*args)
                oxygen=np.maximum(0,initial[:,4:5]+(tree[...,4]-reference[...,4]))
                branch.append(np.stack([tree,rollout(*args,oxygen)]))
            paths.append(np.stack(branch))
        paths=np.stack(paths)
        np.testing.assert_array_equal(paths[:,1],expected)
        for j in [2,3]:
            np.testing.assert_allclose(air[:,1].sum(2),air[:,j].sum(2),rtol=0,atol=1e-9)
        np.savez_compressed(OUT/f'fold{fold}.npz',dates=dates,u=u,air=air,paths=paths,
                            sources=SOURCES,arms=ARMS,models=MODELS)
        scores=minutes(paths)
        for day in np.unique(dates):
            values=scores[:,:,:,dates==day].mean(axis=3)
            for i,source in enumerate(SOURCES):
                for m,model in enumerate(MODELS):
                    for e,metric in enumerate(('nh4','do')):
                        rows.append((fold,day,source,model,metric,*values[i,:,m,e]))
    daily=pd.DataFrame(rows,columns=['fold','date','source','model','metric',*ARMS])
    daily.to_csv(OUT/'daily.csv',index=False)
    starts=np.random.default_rng(0).integers(9,size=(3000,3,3))
    indices=(9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    intervals=[]
    for keys,frame in daily.groupby(['source','model','metric']):
        frame=frame.sort_values(['fold','date'])
        for a,b in PAIRS:
            v=(frame[a]-frame[b]).to_numpy()
            lo,hi=np.quantile(v[indices].mean(1),[.025,.975])
            intervals.append((*keys,a,b,v.mean(),lo,hi))
    table=pd.DataFrame(intervals,columns='source model metric arm baseline mean lo hi'.split())
    table.to_csv(OUT/'intervals.csv',index=False)
    print(table[table.source=='bounded'].to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    smoke() if parser.parse_args().smoke else run()
