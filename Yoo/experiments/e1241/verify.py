"""Audit the saved gradients with PyTorch likelihood derivatives and replay each arm."""
import itertools
import json
import numpy as np
import pandas as pd
import torch
from update import HERE, OUT, old, native, project, ARMS


def verify_fit(agent, seed, episodes):
    with np.load(OUT/f'fit_{seed}.npz') as z:
        obs,eps,std,mu,values,g,steps = [z[k] for k in ('obs','eps','sigma','means','values','grads','steps')]
        assert list(zip(z['day'],z['member'])) == episodes
    assert values.shape==(4,80,95,3)
    rng = np.random.default_rng(124100+seed)
    np.testing.assert_equal(eps,rng.standard_normal((95,320)).T.reshape(4,80,95))
    raw = mu+std*eps
    np.testing.assert_allclose(values[...,0],4500*(1+raw.clip(-1,1)),rtol=0,atol=1e-8)
    c = np.stack((values[...,0]/4,15*(values[...,1]>4),15*(values[...,2]>2)),axis=-1)
    weights = np.empty_like(c)
    cumulative = np.zeros_like(c[:,:,0])
    for t in reversed(range(95)):
        cumulative += c[:,:,t]
        for i in range(4):
            weights[i,:,t] = cumulative[i]-np.delete(cumulative,i,axis=0).mean(0)
    recomputed = np.zeros_like(g)
    squared = np.zeros(2)
    layer = agent.pi[-1]
    for ids in np.array_split(np.arange(eps.size),40):
        x = agent._t(agent.obs_normalizer(obs.reshape(-1,13)[ids]))
        dist = agent.dist(x)
        np.testing.assert_allclose(dist.mean.detach().numpy().ravel(),mu.ravel()[ids],atol=2e-6,rtol=0)
        logp = dist.log_prob(agent._t(raw.ravel()[ids,None])).ravel()
        for j in range(3):
            a,b = torch.autograd.grad((logp*agent._t(weights.reshape(-1,3)[ids,j])).sum(),(layer.weight,layer.bias),retain_graph=j<2)
            recomputed[j] += np.r_[a.numpy().ravel(),b.numpy()]/320
        with torch.no_grad():
            hidden = agent.pi[:-1](agent.policy_input(x)).numpy()
        squared += ((hidden@steps[:,:-1].T+steps[:,-1])**2).sum(0)
    for j in range(3):
        assert np.linalg.norm(recomputed[j]-g[j]) < 2e-5*max(1,np.linalg.norm(g[j]))
    u = -g[0]/np.linalg.norm(g[0])
    normal = g[1:]/np.linalg.norm(g[1:],axis=1,keepdims=True)
    options = []
    for k in range(3):
        for subset in itertools.combinations(range(2),k):
            a = normal[list(subset)]
            v = u - np.linalg.pinv(a)@(a@u) if k else u
            if max(normal@v)<1e-9:
                options.append(v)
    target = min(options,key=lambda v:np.linalg.norm(u-v))
    for i,v in enumerate([u,target]):
        if np.linalg.norm(v)<1e-10:
            np.testing.assert_equal(steps[i],0)
        else:
            np.testing.assert_allclose(steps[i]/np.linalg.norm(steps[i]),v/np.linalg.norm(v),atol=1e-8)
            np.testing.assert_allclose(np.sqrt(squared[i]/eps.size),.02,atol=1e-7)
    return steps


def audit():
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    np.testing.assert_allclose(project(np.array([1.,-1.]),np.eye(2)),[0,-1],atol=1e-12)
    train = json.loads((HERE.parent/'e30/data_manifest.json').read_text())['splits']['train']
    days = train[148:161]+train[168:188]
    fit = list(itertools.product(days[:16],range(5)))
    evaluate = list(itertools.product(days[16:],range(5)))
    _,data = old.load_development(None)
    envs = {w:old.HistoryEnv({d:data[d] for d in days},old.fast.Dynamics(p/'surrogate.pkl')) for w,p in old.WORLDS.items()}
    levels = pd.read_csv(HERE/'levels.csv').set_index(['seed','world','arm'])
    scores = pd.read_csv(HERE/'scores.csv').set_index(['seed','world','arm','reference'])
    assert levels.index.is_unique and scores.index.is_unique and len(scores)==len(levels)==48
    archived = []
    for s in range(8):
        agent = old.load('full',s)
        steps = verify_fit(agent,s,fit)
        for w,env in envs.items():
            with np.load(OUT/f'{w}_{s}.npz') as z:
                assert list(zip(z['day'],z['member']))==evaluate and list(z['arms'])==list(ARMS)
                paths = z['values']
            assert paths.shape==(3,85,95,3) and np.isfinite(paths).all()
            original = native('full',s,w,evaluate)
            archived.append([s,w,*np.mean(abs(original-paths[0]),axis=(0,1))])
            for i,arm in enumerate(ARMS):
                vals = paths[i]
                level = [vals[...,0].sum()/340,(vals[...,1]>4).sum()*15/85,(vals[...,2]>2).sum()*15/85]
                np.testing.assert_allclose(levels.loc[s,w,arm],level)
                sample = vals[[0,-1]]
                obs = env.reset([evaluate[0],evaluate[-1]])
                for t in range(95):
                    with torch.no_grad():
                        x = agent._t(agent.obs_normalizer(obs))
                        mean = agent.dist(x).mean.numpy().ravel().astype(float)
                        if i:
                            h = agent.pi[:-1](agent.policy_input(x)).numpy()
                            mean += h@steps[i-1,:-1]+steps[i-1,-1]
                    np.testing.assert_allclose(4500*(1+mean.clip(-1,1)),sample[:,t,0],atol=.05,rtol=0)
                    obs,_,_,done,_ = env.step(sample[:,t,0]/4500-1)
                    np.testing.assert_allclose(env.state[:,0],sample[:,t,1],atol=1e-8,rtol=0)
                    np.testing.assert_allclose(env.state[:,2:].max(1),sample[:,t,2],atol=1e-8,rtol=0)
                assert done
            for a,b in ((1,0),(2,0),(2,1)):
                va,vb = [levels.loc[s,w,ARMS[i]].to_numpy() for i in (a,b)]
                dd = va-vb
                row = scores.loc[s,w,ARMS[a],ARMS[b]]
                np.testing.assert_allclose(row.iloc[:4].astype(float),[100*dd[0]/vb[0],*dd],atol=1e-8)
                assert row.passed==(va[0]<=.99*vb[0] and max(dd[1:])<=1e-9)
    df = pd.DataFrame(archived,columns=['seed','world','mae_air','mae_nh4','mae_do'])
    df.to_csv(HERE/'archived_comparison.csv',index=False)
    print('Autograd verified for 8 seeds, 243200 fit transitions. Active-set projection and output RMS verified.')
    print('4080 evaluation episodes, 48 levels, 48 contrasts, 96 separate sklearn trajectories verified.')
    print('Largest seed/world MAE relative to archived baseline:',df.iloc[:,2:].max().to_dict())


if __name__=='__main__':
    audit()
