"""One output-layer policy gradient step with two optional water-quality constraints."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import nnls
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e1207'))
from replay import allowed_days, native, old

OUT = Path(os.environ.get('E1241_OUT',old.root / 'e1241'))
ARMS = ('original', 'air', 'projected')


def features(agent, obs):
    norm = agent._t(agent.obs_normalizer(obs))
    hidden = agent.pi[:-1](agent.policy_input(norm))
    return np.column_stack((hidden.numpy(), np.ones(len(obs)))), agent.dist(norm)


def gradients(phi, eps, sigma, paths):
    costs = np.stack((paths[...,0]*.25, (paths[...,1]>4)*15, (paths[...,2]>2)*15), axis=-1)
    returns = costs[:,:,::-1].cumsum(axis=2)[:,:,::-1]
    centered = (4*returns-returns.sum(axis=0,keepdims=True))/3
    scores = phi*(eps/sigma)[...,None]
    return centered.reshape(-1,3).T @ scores.reshape(-1,phi.shape[-1]) / np.prod(paths.shape[:2])


def project(direction, constraints):
    lengths = np.linalg.norm(constraints,axis=1)
    nonzero = lengths>0
    normals = constraints[nonzero]/lengths[nonzero,None]
    if not len(normals):
        return direction.copy()
    multipliers = nnls(normals.T,direction)[0]
    result = direction-multipliers@normals
    assert np.all(normals@result<1e-9)
    return result


def fit(env, agent, seed, episodes, *, rng_base=124100, out=OUT):
    rng = np.random.default_rng(rng_base+seed)
    obs = env.reset(episodes*4)
    n = len(obs)
    observations = np.empty((n,env.T,obs.shape[-1]),dtype=obs.dtype)
    phi = np.empty((n,env.T,agent.pi[-1].in_features+1))
    eps = np.empty((n,env.T))
    means = np.empty_like(eps)
    values = np.empty((n,env.T,3))
    sigma = float(agent.log_std.exp().item())
    for t in range(env.T):
        observations[:,t] = obs
        phi[:,t],dist = features(agent,obs)
        eps[:,t] = rng.standard_normal(n)
        means[:,t] = dist.mean.numpy().ravel()
        obs,_,_,done,info = env.step(np.clip(means[:,t]+sigma*eps[:,t],-1,1))
        values[:,t] = np.column_stack((info['air'],env.state[:,0],env.state[:,2:].max(1)))
    assert done
    def replicas(x):
        return x.reshape(4,len(episodes),*x.shape[1:])
    g = gradients(replicas(phi),replicas(eps),sigma,replicas(values))
    descent = -g[0]/np.linalg.norm(g[0])
    steps = np.stack((descent,project(descent,g[1:])))
    for v in steps:
        if np.linalg.norm(v) <= 1e-10:
            v.fill(0)
        else:
            v *= .02/np.sqrt(np.mean((phi@v)**2))
    old.put(out/f'fit_{seed}.npz',dict(obs=replicas(observations),eps=replicas(eps),sigma=sigma,
            means=replicas(means),values=replicas(values),grads=g,steps=steps,
            day=[d for d,_ in episodes],member=[m for _,m in episodes]))
    return steps


@torch.no_grad()
def run(seed):
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    days = allowed_days()
    _,records = old.load_development(None)
    envs = {w:old.HistoryEnv({d:records[d] for d in days},old.fast.FastDynamics(p/'surrogate.pkl'))
            for w,p in old.WORLDS.items()}
    episodes = [(d,m) for d in days[:16] for m in range(5)]
    agent = old.load('full',seed)
    steps = fit(envs['v11'],agent,seed,episodes)
    for world,env in envs.items():
        paths = []
        for i,arm in enumerate(ARMS):
            policy = old.load('full',seed)
            if i:
                layer = policy.pi[-1]
                delta = torch.from_numpy(steps[i-1]).to(layer.weight)
                layer.weight.add_(delta[:-1].reshape_as(layer.weight))
                layer.bias.add_(delta[-1])
            raw = old.rollout(env,days[16:],policy)
            paths.append(np.stack([raw[k] for k in ('air','nh4','do')],axis=-1))
        old.put(OUT/f'{world}_{seed}.npz',dict(values=paths,day=raw['day'],member=raw['member'],arms=ARMS))
        print(seed,world,'complete',flush=True)


def summarize():
    rows = []
    contrasts = []
    for seed in range(8):
        for w in old.WORLDS:
            with np.load(OUT/f'{w}_{seed}.npz') as z:
                v = z['values']
            levels = np.column_stack((v[...,0].sum(2).mean(1)*.25,
                (v[...,1]>4).sum(2).mean(1)*15,(v[...,2]>2).sum(2).mean(1)*15))
            for arm,level in zip(ARMS,levels):
                rows.append([seed,w,arm,*level])
            for a,b in ((2,0),(1,0),(2,1)):
                delta = levels[a]-levels[b]
                pct = 100*delta[0]/levels[b,0]
                contrasts.append([seed,w,ARMS[a],ARMS[b],pct,*delta,pct<=-1 and max(delta[1:])<=0])
    pd.DataFrame(rows,columns=['seed','world','arm','air_m3_day','nh_minutes','do_minutes']).to_csv(HERE/'levels.csv',index=False)
    scores = pd.DataFrame(contrasts,columns=['seed','world','arm','reference','air_pct','air_delta','nh_delta','do_delta','passed'])
    scores.to_csv(HERE/'scores.csv',index=False)
    print(scores.groupby(['arm','reference','world']).agg({'air_pct':'mean','nh_delta':'mean','do_delta':'mean','passed':'sum'}))
    print(scores.groupby(['arm','reference','seed']).passed.all().groupby(level=[0,1]).sum())


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(2) as workers:
        list(workers.map(run,range(8)))
    summarize()
