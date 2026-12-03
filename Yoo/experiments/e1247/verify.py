"""Validate daily mixtures from trajectories and an independent interior point solution."""
import itertools
import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog
import torch
from choose import BANK, HERE, NAMES, OUT, SOURCE, WORLDS, old


def check_optimum(d, weights):
    # Maximize the worst saving, with one inequality per model and indicator.
    air = d[:, :, 0]
    water = d[:, :, 1:].transpose(0, 2, 1).reshape(4, 10)
    matrix = np.vstack([np.column_stack([air, np.ones(2)]),
                        np.column_stack([water,np.zeros(4)])])
    lp = linprog([0.]*10+[-1.], A_ub=matrix, b_ub=np.zeros(6),
                 A_eq=[[1.]*10+[0.]], b_eq=[1.], bounds=[(0,None)]*10+[(None,None)],
                 method="highs-ipm")
    assert lp.success
    feasible = (water <= 1e-8).all(0)
    best_single = -air.max(0)[feasible].min()
    for name, optimum in (("single",best_single), ("mixed",-lp.fun)):
        w = weights[name]
        assert min(w) >= -1e-10 and abs(w.sum()-1) < 1e-9
        assert (water @ w <= 1e-8).all()
        np.testing.assert_allclose(-(air @ w).max(), optimum, atol=1e-7)
        if name == "single":
            assert np.count_nonzero(w) == 1
    assert -lp.fun >= best_single-1e-8


@torch.no_grad()
def verify():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    train=json.loads((HERE.parent/'e30/data_manifest.json').read_text())['splits']['train']
    dates=train[148:161]+train[168:188]
    _,records=old.load_development(None)
    envs={w:old.HistoryEnv({d:records[d] for d in dates[:16]},old.fast.Dynamics(p/'surrogate.pkl'))
          for w,p in old.WORLDS.items()}
    sw=pd.read_csv(OUT/'weights.csv').set_index(['seed','source','method','arm'])
    sc=pd.read_csv(OUT/'scores.csv').set_index(['seed','source','method','period','world'])
    assert len(sw)==320 and len(sc)==128
    for seed in range(8):
        d={}
        with np.load(BANK/f'update_{seed}.npz') as z:
            params=np.repeat(np.vstack((np.zeros_like(z['steps'][0]), z['steps'])),2,axis=0)
        agent=old.load('full',seed)
        for period in ('early','late'):
            per_world=[]
            days=dates[:16] if period=='early' else dates[16:]
            ep=list(itertools.product(days,range(5)))
            for world in WORLDS:
                if period=='early':
                    with np.load(OUT/f'early_{world}_{seed}.npz') as z:
                        assert tuple(z['arms'])==NAMES and list(zip(z['day'],z['member']))==ep
                        arr=z['values']
                    with np.load(SOURCE/'review_early'/f'{world}_{seed}.npz') as z:
                        np.testing.assert_equal(arr[:2],z['values'][[0,2]])
                    sample=arr[:,[0,-1]].reshape(20,95,3)
                    env=envs[world]
                    obs=env.reset([ep[0],ep[-1]]*10)
                    for t in range(95):
                        x=agent._t(agent.obs_normalizer(obs))
                        h=agent.pi[:-1](agent.policy_input(x)).numpy()
                        mean=agent.dist(x).mean.numpy().ravel()
                        command=4500*(1+(mean+(h*params[:,:-1]).sum(1)+params[:,-1]).clip(-1,1))
                        np.testing.assert_allclose(command, sample[:,t,0],atol=.06,rtol=0)
                        obs,_,_,done,_=env.step(sample[:,t,0]/4500-1)
                        np.testing.assert_allclose(env.state[:,0],sample[:,t,1],atol=1e-8,rtol=0)
                        np.testing.assert_allclose(env.state[:,2:].max(1),sample[:,t,2],atol=1e-8,rtol=0)
                    assert done
                else:
                    with np.load(BANK/f'{world}_{seed}.npz') as z, np.load(SOURCE/f'{world}_{seed}.npz') as ref:
                        assert list(zip(z['day'],z['member']))==ep
                        arr=np.concatenate((ref['values'][:1],z['values']))
                assert arr.shape==(10,len(ep),95,3) and np.isfinite(arr).all()
                daily=np.stack([arr[...,0].sum(2)/4,(arr[...,1]>4).sum(2)*15,(arr[...,2]>2).sum(2)*15], axis=-1)
                m=daily.mean(1)
                diff=(daily-daily[0]).mean(1)
                diff[:,0] *= 100/m[0,0]
                per_world.append(diff)
            d[period]=np.stack(per_world)
        for source,period in [('early','early'),('oracle','late')]:
            weights={method:np.array([sw.loc[(seed,source,method,arm),'weight'] for arm in NAMES]) for method in ('single','mixed')}
            check_optimum(d[period],weights)
            for method,w in weights.items():
                if source=='early':
                    with np.load(OUT/f'selection_{seed}.npz') as z:
                        np.testing.assert_allclose(w,z['weights'][int(method=='mixed')],atol=1e-12)
                for evaluated,change in d.items():
                    for world,block in zip(WORLDS,change):
                        air,nh,do=w@block
                        row=sc.loc[seed,source,method,evaluated,world]
                        np.testing.assert_allclose(row.iloc[:3].astype(float),[-air,nh,do],atol=1e-8)
                        assert row.success==(-air>=1-1e-8 and max(nh,do)<=1e-8)
        print('verified',seed,flush=True)
    print('Verified 16 early files, 320 endpoint replays, 16 mixture optima, 128 scores and 320 weights.')


if __name__=='__main__':
    verify()
