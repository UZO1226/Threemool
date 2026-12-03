"""Reconstruct endpoint commands and process states, then independently count all costs."""
import itertools
import json
import numpy as np
import pandas as pd
import torch
from paired_actions import ARMS, HERE, OUT, SOURCE, old


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    train=json.loads((HERE.parent/'e30/data_manifest.json').read_text())['splits']['train']
    dates=train[148:161]+train[168:188]
    _,data=old.load_development(None)
    envs={w:old.HistoryEnv({day:data[day] for day in dates},old.fast.Dynamics(path/'surrogate.pkl'))
          for w,path in old.WORLDS.items()}
    scores=pd.read_csv(OUT/'scores.csv').set_index(['seed','world','period','mode'])
    levels=pd.read_csv(OUT/'levels.csv').set_index(['seed','world','period','mode','arm'])
    assert (len(scores),len(levels))==(128,256)
    for seed in range(8):
        agent=old.load('full',seed)
        sigma=agent.log_std.exp().item()
        with np.load(SOURCE/f'update_{seed}.npz') as z:
            steps=np.repeat(z['steps'][[0,2]],2,axis=0)
        for ix,(period,days) in enumerate([('early',dates[:16]),('late',dates[16:])]):
            ep=list(itertools.product(days,range(5)))
            eps=np.random.Generator(np.random.PCG64(np.random.SeedSequence([1249,seed,ix]))).normal(size=(8,len(ep),95))
            folder=SOURCE/'review_early' if ix==0 else SOURCE
            for w,env in envs.items():
                with np.load(OUT/f'{w}_{period}_{seed}.npz') as z:
                    assert list(zip(z['day'],z['member']))==ep and tuple(z['arms'])==ARMS
                    np.testing.assert_equal(z['eps'],eps)
                    assert z['sigma']==sigma
                    v=z['values']
                assert v.shape==(2,8,len(ep),95,3) and np.isfinite(v).all()
                sample=np.stack((v[:,0,0],v[:,-1,-1]),axis=1).reshape(4,95,3)
                noise=np.stack((eps[0,0],eps[-1,-1],eps[0,0],eps[-1,-1]))
                obs=env.reset([ep[0],ep[-1]]*2)
                for t in range(95):
                    x=agent._t(agent.obs_normalizer(obs))
                    base=agent.dist(x).mean.numpy().ravel()
                    phi=agent.pi[:-1](agent.policy_input(x)).numpy()
                    mean=base+(phi*steps[:,:-1]).sum(1)+steps[:,-1]
                    expected=4500*(1+(mean+sigma*noise[:,t]).clip(-1,1))
                    np.testing.assert_allclose(expected,sample[:,t,0],rtol=0,atol=.06)
                    obs,_,_,done,_=env.step(sample[:,t,0]/4500-1)
                    np.testing.assert_allclose(env.state[:,0],sample[:,t,1],rtol=0,atol=1e-8)
                    np.testing.assert_allclose(env.state[:,2:].max(1),sample[:,t,2],rtol=0,atol=1e-8)
                assert done
                with np.load(folder/f'{w}_{seed}.npz') as ref:
                    assert list(zip(ref['day'],ref['member']))==ep
                    base=ref['values'][[0,2]]
                for mode,paths in [('mean',base),('sample',v),('first4',v[:,:4]),('last4',v[:,4:])]:
                    m=[]
                    for arm,path in zip(ARMS,paths):
                        rows=path.reshape(-1,95,3)
                        level=np.array([rows[:,:,0].mean()*23.75,(rows[:,:,1]>4).mean()*1425,(rows[:,:,2]>2).mean()*1425])
                        np.testing.assert_allclose(levels.loc[(seed,w,period,mode,arm)],level,atol=1e-8)
                        m.append(level)
                    pct=100*(m[0][0]-m[1][0])/m[0][0]
                    if mode=='mean':
                        baseline_pct=pct
                    nh,do=(m[1]-m[0])[1:]
                    row=scores.loc[(seed,w,period,mode)]
                    np.testing.assert_allclose(row.iloc[:4].astype(float),[pct,nh,do,pct-baseline_pct],atol=1e-8)
                    assert row.positive==(pct-baseline_pct>1e-8)
                    assert row.joint==(pct>=1-1e-8 and max(nh,do)<=1e-8)
        print('verified',seed,flush=True)
    print('Verified 32 trajectory arrays, 42240 stochastic episodes, 128 independent endpoint replays and all score entries.')


if __name__=='__main__':
    main()
