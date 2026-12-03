"""Verify actuator inputs, slow dynamics, aggregation and cross-model seed gates."""
import numpy as np
import pandas as pd
import torch
from filtered import ARMS, OUT, TABLES, WORLDS, allowed_days, old


def score(v):
    air = v[:,:,0]
    second = air[:,2:]+air[:,:-2]-2*air[:,1:-1]
    n = len(air)
    return np.array([air.sum()/(4*n),15*np.count_nonzero(v[:,:,1]>4)/n,
                     15*np.count_nonzero(v[:,:,2]>2)/n,abs(second).mean()])


@torch.no_grad()
def verify():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    days = allowed_days()
    _, records = old.load_development(None)
    levels = pd.read_csv(TABLES/'levels.csv').set_index(['world','seed','method'])
    gates = pd.read_csv(TABLES/'gates.csv').set_index(['world','seed','arm','reference'])
    pair = pd.read_csv(TABLES/'paired.csv').set_index(['arm','reference','seed'])
    checks = {}
    for world in WORLDS:
        for seed in range(8):
            name = f'{world}_{seed}.npz'
            with np.load(OUT/name) as src, np.load(old.root/'e1210'/name) as base:
                x = src['values']
                ref = {arm:base['values'][base['arms'].tolist().index(arm)] for arm in
                       ('full_native','frozen_native','full_zero','record')}
                np.testing.assert_array_equal(src['days'],days)
                np.testing.assert_array_equal(base['days'],days)
            assert x.shape==(2,165,95,5) and np.isfinite(x).all()
            prev = np.concatenate([x[:,:,:1,4],x[:,:,:-1,4]],axis=2)
            command = (1+np.clip(x[...,3]+(prev+x[...,4])/2,-1,1))*4500
            np.testing.assert_allclose(command,x[...,0],atol=.002,rtol=0)
            for method,arr in ref.items():
                np.testing.assert_allclose(score(arr),levels.loc[world,seed,method],rtol=1e-10)
            for j,arm in enumerate(ARMS):
                measured = score(x[j])
                np.testing.assert_allclose(measured,levels.loc[world,seed,arm+'_filtered'],rtol=1e-10)
                basearm = arm+'_native'
                np.testing.assert_allclose(x[j,:,0,0],ref[basearm][:,0,0],rtol=0,atol=.05)
                for method in [basearm,'record']:
                    original = score(ref[method])
                    a,n,d,s = [measured[0]<=original[0]*.99,measured[1]<=original[1],
                               measured[2]<=original[2],measured[3]<original[3]]
                    flags = [a,n,d,s,a and n and d]
                    np.testing.assert_array_equal(gates.loc[world,seed,arm,method],flags)
                    checks.setdefault((arm,method,seed),[]).append(flags)
            if seed==0:
                env = old.HistoryEnv({days[0]:records[days[0]]},old.fast.Dynamics(old.WORLDS[world]/'surrogate.pkl'))
                obs = env.reset([(days[0],0)]*2)
                agents = [old.load(a,seed) for a in ARMS]
                for t in range(95):
                    for i,agent in enumerate(agents):
                        normalized = agent._t(agent.obs_normalizer(obs[i:i+1]))
                        prior = agent.prior_action(normalized)
                        residual = agent.dist(normalized).mean-prior
                        np.testing.assert_allclose([prior.item(),residual.item()],x[i,0,t,3:],atol=3e-5,rtol=0)
                    obs,*_ = env.step(x[:,0,t,0]/4500-1)
                    np.testing.assert_allclose(env.state[:,0],x[:,0,t,1],atol=1e-8,rtol=0)
                    np.testing.assert_allclose(env.state[:,2:].max(1),x[:,0,t,2],atol=1e-8,rtol=0)
    for key,flags in checks.items():
        np.testing.assert_array_equal(pair.loc[key],np.all(flags,axis=0))
    print('Verified 5280 filtered paths, 95 actions per path, four metrics, all per-world and paired gates.')
    print('Both arms and worlds also checked with reference dynamics and residual from native distribution on seed 0/day 0/member 0.')


if __name__=='__main__':
    verify()
