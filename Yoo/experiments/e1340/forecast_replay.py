"""Use a frozen hourly forecast to set a constant five-zone flow schedule."""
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
OUT = Path(os.getenv('E1340_OUT', ROOT/'e1340'))
ARMS = ('hold','known','water','future')
MODELS = ('tree','anchored')
PAIRS = (('water','hold'),('water','known'),('water','future'),('future','hold'))


def allocate(current, totals):
    current_total = current.sum(-1,keepdims=True)
    shares = np.divide(current,current_total,out=np.full_like(current,.2),where=current_total>0)
    return shares*np.maximum(0,totals)[...,None]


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
    current = np.array([[1.,2,3,4,0],[0.,0,0,0,0],[1,0,0,0,0]])
    target = np.array([20.,5.,-2.])
    np.testing.assert_array_equal(allocate(current,target),[[2,4,6,8,0],[1]*5,[0]*5])


def run():
    OUT.mkdir(exist_ok=True)
    if any(OUT.iterdir()):
        raise FileExistsError(OUT)
    with np.load(ROOT/'e1287/inputs.npz') as src:
        order=src['days'].argsort()
        days,state,exo,flow=[src[k][order] for k in ('days','state','exo','zone')]
    rows, support=[],[]
    for fold in range(3):
        with np.load(ROOT/f'e1332/fold{fold}.npz') as pred:
            mask=pred['u']<=87
            dates,u=pred['days'][mask],pred['u'][mask]
            known,water=[pred[name][mask,0] for name in ('known','known_fresh')]
            train=flow[np.searchsorted(days,pred['train'])]
        d=np.searchsorted(days,dates)
        current=flow[d,u]
        previous_total=flow[d,u-1].sum(-1)
        times=u[:,None]+np.arange(1,5)
        actual=flow[d[:,None],times].sum(-1).mean(1)
        targets=np.stack([current.sum(-1),previous_total+known,previous_total+water,actual])
        commands=allocate(current,targets)
        commands[0]=current
        paths=[]
        initial=state[d,u+1]
        env=exo[d[:,None],times]
        banks,upper=joblib.load(ROOT/f'e1322/models{fold}.joblib')
        for command in commands:
            air=np.repeat(command[:,None],4,axis=1)
            args=banks[1],upper,initial,env,air,current
            tree=rollout(*args)
            if not paths:
                reference=tree
            oxygen=np.maximum(0,initial[:,4:5]+(tree[...,4]-reference[...,4]))
            paths.append(np.stack([tree,rollout(*args,oxygen)]))
        paths=np.stack(paths)
        np.savez_compressed(OUT/f'fold{fold}.npz',dates=dates,u=u,commands=commands,targets=targets,
                            paths=paths,arms=ARMS,models=MODELS)
        levels=commands.sum(-1)
        score=minutes(paths)
        for i,arm in enumerate(ARMS):
            outside=((commands[i]<train.min((0,1)))|(commands[i]>train.max((0,1)))).any(1)
            support.append((fold,arm,(targets[i]<0).sum(),outside.sum(),len(u)))
        for day in np.unique(dates):
            subset=dates==day
            for i,arm in enumerate(ARMS):
                for m,model in enumerate(MODELS):
                    rows.append((fold,day,arm,model,*score[i,m,subset].mean(0),
                                 levels[i,subset].mean(),abs(levels[i,subset]-actual[subset]).mean()))
    daily=pd.DataFrame(rows,columns='fold date arm model nh4 do volume forecast_mae'.split())
    daily.to_csv(OUT/'daily.csv',index=False)
    pd.DataFrame(support,columns='fold arm clipped outside windows'.split()).to_csv(OUT/'support.csv',index=False)
    starts=np.random.default_rng(0).integers(9,size=(3000,3,3))
    indices=(9*np.arange(3)[None,:,None,None]+(starts[...,None]+np.arange(3))%9).reshape(-1,27)
    intervals=[]
    for model in MODELS:
        for metric in ('nh4','do','volume','forecast_mae'):
            if metric in ('volume','forecast_mae') and model!='tree':
                continue
            frame=daily[daily.model==model].pivot(index=['fold','date'],columns='arm',values=metric)
            for a,b in PAIRS:
                v=(frame[a]-frame[b]).to_numpy()
                lo,hi=np.quantile(v[indices].mean(1),[.025,.975])
                label=model if metric in ('nh4','do') else 'common'
                intervals.append((label,metric,a,b,v.mean(),lo,hi))
    table=pd.DataFrame(intervals,columns='model metric arm baseline mean lo hi'.split())
    table.to_csv(OUT/'intervals.csv',index=False)
    print(table.to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    smoke() if parser.parse_args().smoke else run()
