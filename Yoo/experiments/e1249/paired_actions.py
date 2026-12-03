"""Evaluate the fixed FCSRL update with the action distribution used to fit it."""
from concurrent.futures import ProcessPoolExecutor
import itertools
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1245'))
from direction import SOURCE, allowed_days, old

OUT=Path(os.environ.get('E1249_OUT',old.root/'e1249'))
PERIODS=('early','late')
ARMS=('original','projected')
REPEATS=8


def actions(mu,sigma,eps):
    return np.clip(mu+sigma*eps,-1,1)


@torch.no_grad()
def run(seed):
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    dates=allowed_days()
    _,data=old.load_development(None)
    agents=[old.load('full',seed) for _ in ARMS]
    with np.load(SOURCE/f'update_{seed}.npz') as z:
        p=torch.from_numpy(z['steps'][2]).to(agents[1].pi[-1].weight)
    layer=agents[1].pi[-1]
    layer.weight.add_(p[:-1].reshape_as(layer.weight))
    layer.bias.add_(p[-1])
    sigma=float(agents[0].log_std.exp().item())
    for ix,period in enumerate(PERIODS):
        days=dates[:16] if ix==0 else dates[16:]
        ep=list(itertools.product(days,range(5)))
        n=len(ep)
        eps=np.random.default_rng([1249,seed,ix]).standard_normal((REPEATS,n,95))
        for w,path in old.WORLDS.items():
            env=old.HistoryEnv({day:data[day] for day in days},old.fast.FastDynamics(path/'surrogate.pkl'))
            paths=np.empty((2,REPEATS,n,95,3))
            for arm,agent in enumerate(agents):
                obs=env.reset(ep*REPEATS)
                for t in range(95):
                    dist=agent.dist(agent._t(agent.obs_normalizer(obs)))
                    mean=dist.mean.numpy().ravel()
                    if t==0:
                        np.testing.assert_allclose(dist.stddev.numpy(),sigma)
                    a=actions(mean,sigma,eps[:,:,t].ravel())
                    obs,_,_,done,info=env.step(a)
                    paths[arm,:,:,t]=np.column_stack((info['air'],env.state[:,0],env.state[:,2:].max(1))).reshape(REPEATS,n,3)
                assert done
            old.put(OUT/f'{w}_{period}_{seed}.npz',dict(values=paths,sigma=sigma,eps=eps,day=[d for d,_ in ep], member=[m for _,m in ep], arms=ARMS))
    print('completed',seed,flush=True)


def measures(v):
    return np.stack([v[...,0].sum(-1).mean(-1)/4,(v[...,1]>4).sum(-1).mean(-1)*15,(v[...,2]>2).sum(-1).mean(-1)*15],axis=-1)


def summarize():
    scores=[]
    levels=[]
    for seed,w,period in itertools.product(range(8),old.WORLDS,PERIODS):
        folder=SOURCE/'review_early' if period=='early' else SOURCE
        with np.load(folder/f'{w}_{seed}.npz') as z:
            det=measures(z['values'][[0,2]])
        with np.load(OUT/f'{w}_{period}_{seed}.npz') as z:
            stoch=measures(z['values'])
        for mode,m in [('mean',det),('sample',stoch.mean(1)),('first4',stoch[:,:4].mean(1)),('last4',stoch[:,4:].mean(1))]:
            for arm,point in zip(ARMS,m):
                levels.append([seed,w,period,mode,arm,*point])
            saving=100*(1-m[1,0]/m[0,0])
            nh,do=(m[1]-m[0])[1:]
            gap=saving-100*(1-det[1,0]/det[0,0])
            scores.append([seed,w,period,mode,saving,nh,do,gap,gap>1e-8,saving>=1-1e-8 and max(nh,do)<=1e-8])
    pd.DataFrame(levels,columns='seed world period mode arm air nh do'.split()).to_csv(OUT/'levels.csv',index=False)
    pd.DataFrame(scores,columns='seed world period mode saving nh_diff do_diff gap positive joint'.split()).to_csv(OUT/'scores.csv',index=False)


if __name__=='__main__':
    np.testing.assert_equal(actions(np.array([0.,.9,-.9]),.2,np.array([1.,2.,-2.])),[.2,1.,-1.])
    OUT.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run,range(8)))
    summarize()
