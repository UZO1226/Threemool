"""Select constraints by direction agreement between alternating fit dates."""
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1241'))
from update import allowed_days, fit, old, project
from review_split import cos, moments

OUT=Path(os.getenv('E1242_OUT',old.root/'e1242'))
ARMS=('original','air','always','selected')
PAIRS=((1,0),(2,0),(3,0),(3,2))


def directions(half, gram):
    gradients=half.mean(0)
    agreement=cos(*half)
    accepted=agreement>=.5
    air=-gradients[0]
    length=np.linalg.norm(air)
    if length:
        air=air/length
    always=project(air,gradients[1:])
    selected=project(air,gradients[1:][accepted[1:]]) if accepted[0] else np.zeros_like(air)
    steps=np.stack((np.zeros_like(air),air,always,selected))
    for step in steps:
        if np.linalg.norm(step)>1e-10:
            step*=.02/np.sqrt(step@gram@step)
        else:
            step.fill(0)
    return agreement,steps


def smoke():
    g=np.array([[1.,0.],[-1.,1.],[0.,1.]])
    both=np.repeat(g[None],2,axis=0)
    _,v=directions(both,np.eye(2))
    np.testing.assert_allclose(v[2],v[3])
    both[1,0]*=-1
    _,v=directions(both,np.eye(2))
    np.testing.assert_equal(v[3],0)
    np.testing.assert_equal(project(np.array([1.,0.]),np.empty((0,2))),[1,0])


@torch.no_grad()
def run(seed):
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    days=allowed_days()
    _,records=old.load_development(None)
    envs={w:old.HistoryEnv({d:records[d] for d in days},old.fast.FastDynamics(p/'surrogate.pkl'))
          for w,p in old.WORLDS.items()}
    policy=old.load('full',seed)
    episodes=list(itertools.product(days[:16],range(5)))
    mask=np.repeat(np.arange(16)%2==0,5)
    halves=[]
    grams=[]
    for group in range(4):
        folder=OUT/f'group_{group}'
        folder.mkdir(exist_ok=True)
        fit(envs['v11'],policy,seed,episodes,rng_base=124200+100*group,out=folder)
        with np.load(folder/f'fit_{seed}.npz') as z:
            grad,phi=moments(policy,z)
            np.testing.assert_allclose(grad.mean(0),z['grads'],atol=.01,rtol=1e-4)
        halves.append([grad[mask].mean(0),grad[~mask].mean(0)])
        x=phi.reshape(-1,phi.shape[-1])
        grams.append(x.T@x/len(x))
    half=np.mean(halves,axis=0)
    gram=np.mean(grams,axis=0)
    agreement,steps=directions(half,gram)
    old.put(OUT/f'update_{seed}.npz',dict(half=half,gram=gram,cosines=agreement,steps=steps))
    for w,env in envs.items():
        values=[]
        for step in steps:
            a=old.load('full',seed)
            layer=a.pi[-1]
            delta=torch.from_numpy(step).to(layer.weight)
            layer.weight.add_(delta[:-1].reshape_as(layer.weight))
            layer.bias.add_(delta[-1])
            raw=old.rollout(env,days[16:],a)
            values.append(np.stack([raw[k] for k in ('air','nh4','do')],axis=-1))
        old.put(OUT/f'{w}_{seed}.npz',dict(values=values,day=raw['day'],member=raw['member'],arms=ARMS))
    print('completed',seed,agreement,flush=True)


def summarize():
    levels=[]
    scores=[]
    gates=[]
    for s in range(8):
        with np.load(OUT/f'update_{s}.npz') as z:
            gates.append([s,*z['cosines'],*np.linalg.norm(z['steps'][3]-z['steps'][[0,2]],axis=1)])
        for w in old.WORLDS:
            with np.load(OUT/f'{w}_{s}.npz') as z:
                v=z['values']
            m=np.array([v[...,0].sum(2).mean(1)/4,(v[...,1]>4).sum(2).mean(1)*15,(v[...,2]>2).sum(2).mean(1)*15]).T
            for name,row in zip(ARMS,m):
                levels.append([s,w,name,*row])
            for a,b in PAIRS:
                delta=m[a]-m[b]
                pct=100*delta[0]/m[b,0]
                scores.append([s,w,ARMS[a],ARMS[b],pct,*delta,pct<=-1 and max(delta[1:])<=0])
    pd.DataFrame(levels,columns=['seed','world','arm','air','nh','do']).to_csv(OUT/'levels.csv',index=False)
    pd.DataFrame(gates,columns=['seed','air_cos','nh_cos','do_cos','step_norm','distance_always']).to_csv(OUT/'gates.csv',index=False)
    score=pd.DataFrame(scores,columns=['seed','world','arm','ref','air_pct','air_delta','nh_delta','do_delta','passed'])
    score.to_csv(OUT/'scores.csv',index=False)
    print(score.groupby(['arm','ref','world']).agg({'air_pct':'mean','nh_delta':'mean','do_delta':'mean','passed':'sum'}))
    print(score.groupby(['arm','ref','seed']).passed.all().groupby(level=[0,1]).sum())


if __name__=='__main__':
    smoke()
    OUT.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run,range(8)))
    summarize()
