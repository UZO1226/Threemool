"""Reconstruct split estimates and verify the policy changes on separately replayed states."""
import itertools
import json
import numpy as np
import pandas as pd
import torch
from gated import ARMS, HERE, OUT, PAIRS, old


def audit_steps(s,dates):
    agent=old.load('full',s)
    half=np.zeros((2,3,65))
    gram=np.zeros((65,65))
    for group in range(4):
        with np.load(OUT/f'group_{group}/fit_{s}.npz') as z:
            np.testing.assert_equal(z['day'],np.repeat(dates[:16],5))
            np.testing.assert_equal(z['member'],np.tile(np.arange(5),16))
            v=z['values']
            assert v.shape==(4,80,95,3)
            eps=np.random.default_rng(124200+100*group+s).standard_normal((95,320)).T.reshape(4,80,95)
            np.testing.assert_equal(eps,z['eps'])
            np.testing.assert_allclose(v[...,0],4500*(1+(z['means']+z['sigma']*eps).clip(-1,1)),atol=1e-8,rtol=0)
            obs=z['obs']
            sigma=z['sigma']
        costs=np.stack((v[...,0]/4,15*(v[...,1]>4),15*(v[...,2]>2)),axis=-1)
        remaining=costs[:,:,::-1].cumsum(2)[:,:,::-1]
        for replica in range(4):
            w=remaining[replica]-np.delete(remaining,replica,axis=0).mean(0)
            for side in range(2):
                mask=(np.arange(80)//5)%2==side
                x=obs[replica,mask].reshape(-1,13)
                norm=agent._t(agent.obs_normalizer(x))
                h=agent.pi[:-1](agent.policy_input(norm)).numpy()
                phi=np.c_[h,np.ones(len(h))]
                gram+=phi.T@phi/(32*len(h))
                weighted=w[mask]*eps[replica,mask,:,None]/sigma
                half[side]+=weighted.reshape(-1,3).T@phi/(4*4*40)
    with np.load(OUT/f'update_{s}.npz') as z:
        steps=z['steps']
        np.testing.assert_allclose(half,z['half'],atol=.01,rtol=.0001)
        np.testing.assert_allclose(gram,z['gram'],atol=1e-7)
        cosines=(half[0]*half[1]).sum(1)/np.prod(np.linalg.norm(half,axis=2),axis=0)
        np.testing.assert_allclose(z['cosines'],cosines,atol=1e-6)
    g=half.mean(0)
    u=-g[0]/np.linalg.norm(g[0])
    for i,indices in enumerate([[],[1,2],list(np.flatnonzero(cosines[1:]>=.5)+1)],start=1):
        if i==3 and cosines[0]<.5:
            np.testing.assert_equal(steps[i],0)
            continue
        a=g[indices]
        a=a/np.linalg.norm(a,axis=1,keepdims=True)
        candidates=[]
        for k in range(len(a)+1):
            for ids in itertools.combinations(range(len(a)),k):
                basis=a[list(ids)]
                d=u-np.linalg.pinv(basis)@(basis@u) if k else u
                if np.all(a@d<=1e-9):
                    candidates.append(d)
        best=min(candidates,key=lambda d:np.linalg.norm(u-d))
        if np.linalg.norm(best)<=1e-10:
            np.testing.assert_equal(steps[i],0)
        else:
            np.testing.assert_allclose(best*.02/np.sqrt(best@gram@best),steps[i],atol=2e-7)
    return agent,steps,cosines


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    train=json.loads((HERE.parent/'e30/data_manifest.json').read_text())['splits']['train']
    dates=train[148:161]+train[168:188]
    episodes=list(itertools.product(dates[16:],range(5)))
    levels=pd.read_csv(OUT/'levels.csv').set_index(['seed','world','arm'])
    scores=pd.read_csv(OUT/'scores.csv').set_index(['seed','world','arm','ref'])
    gates=pd.read_csv(OUT/'gates.csv').set_index('seed')
    assert len(levels)==len(scores)==64 and levels.index.is_unique and scores.index.is_unique
    _,data=old.load_development(None)
    envs={w:old.HistoryEnv({d:data[d] for d in dates},old.fast.Dynamics(p/'surrogate.pkl')) for w,p in old.WORLDS.items()}
    for s in range(8):
        agent,steps,cosines=audit_steps(s,dates)
        np.testing.assert_allclose(gates.loc[s].values,np.r_[cosines,np.linalg.norm(steps[3]-steps[[0,2]],axis=1)],atol=1e-6)
        for w,env in envs.items():
            with np.load(OUT/f'{w}_{s}.npz') as z:
                v=z['values']
                assert list(zip(z['day'],z['member']))==episodes and list(z['arms'])==list(ARMS)
            assert v.shape==(4,85,95,3) and np.isfinite(v).all()
            with np.load(old.root/f'e1241/{w}_{s}.npz') as z:
                np.testing.assert_equal(v[0],z['values'][0])
            if np.array_equal(steps[3],steps[2]):
                np.testing.assert_equal(v[3],v[2])
            if not np.any(steps[3]):
                np.testing.assert_equal(v[3],v[0])
            sample=v[:,[0,-1]].reshape(8,95,3)
            obs=env.reset([episodes[0],episodes[-1]]*4)
            for t in range(95):
                x=agent._t(agent.obs_normalizer(obs))
                h=agent.pi[:-1](agent.policy_input(x)).numpy()
                base=agent.dist(x).mean.numpy().ravel()
                params=np.repeat(steps,2,axis=0)
                command=4500*(1+(base+(h*params[:,:-1]).sum(1)+params[:,-1]).clip(-1,1))
                np.testing.assert_allclose(command,sample[:,t,0],atol=.06,rtol=0)
                obs,_,_,done,_=env.step(sample[:,t,0]/4500-1)
                np.testing.assert_allclose(env.state[:,0],sample[:,t,1],atol=1e-8,rtol=0)
                np.testing.assert_allclose(env.state[:,2:].max(1),sample[:,t,2],atol=1e-8,rtol=0)
            assert done
            for i,name in enumerate(ARMS):
                vals=v[i].reshape(-1,3)
                np.testing.assert_allclose(levels.loc[s,w,name],
                    [vals[:,0].sum()/340,15*sum(vals[:,1]>4)/85,15*sum(vals[:,2]>2)/85])
            for i,j in PAIRS:
                a,b=[levels.loc[s,w,ARMS[k]].to_numpy() for k in (i,j)]
                row=scores.loc[s,w,ARMS[i],ARMS[j]]
                np.testing.assert_allclose(row.iloc[:4].astype(float),[100*(a[0]/b[0]-1),*(a-b)],atol=1e-8)
                assert row.passed==(a[0]<=.99*b[0] and max(a[1:]-b[1:])<=1e-9)
        print('verified seed',s,flush=True)
    print('Verified 32 independent fit groups, 5440 evaluation episodes, 128 sklearn replays, 64 contrasts.')


if __name__=='__main__':
    main()
