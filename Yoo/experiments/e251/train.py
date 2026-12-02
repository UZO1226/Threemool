"""Categorical PPO-Lag on the seven daily DARROW decisions."""
from dataclasses import replace
from pathlib import Path
import json
import sys

import joblib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e250"))
import policies as rules

p = rules.p
base = p.base
OUT = base.ROOT/"e251"
CFG = replace(base.CONFIG, total_steps=53760, n_env=32, horizon=7, cost_limit=.25, n_chunks=1)
EYE = np.eye(3, dtype=np.float32)


class CategoryAgent(base.PPOLagAgent):
    def dist(self, obs):
        return torch.distributions.Categorical(logits=self.pi(obs).unsqueeze(-2))


def new(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    agent = CategoryAgent(3, 4, config=CFG)
    with torch.no_grad():
        agent.pi[-1].weight.zero_()
        agent.pi[-1].bias.zero_()
    return agent


def tag(agent):
    with torch.no_grad():
        prob = agent.dist(agent._t(EYE)).probs[:, 0].numpy()
    return ''.join(str(i) for i in prob.argmax(1)), prob


def collect(agent, env, model, floor, refs):
    buffer = {k: [] for k in ('obs','act','logp','vr','vc','cost','rew')}
    history = []
    for block in range(7):
        group = np.where(env.state[:,0] <= .3, 0, 1 if block == 0 else 2)
        x = EYE[group]
        with torch.no_grad():
            o = agent._t(x)
            dist = agent.dist(o)
            a = dist.sample()
            logp = dist.log_prob(a).sum(-1)
            vr, vc = agent.values(o)
            for k,v in [('obs',o),('act',a),('logp',logp),('vr',vr),('vc',vc)]:
                buffer[k].append(v.numpy())
        act = a.numpy()[:,0]
        start,stop = 12*block, 95 if block == 6 else 12*(block+1)
        for t in range(start,stop):
            scale=p.LEVELS[act,int(t%12>=6)] if t<84 else 1.
            _, step = p.advance(env,model,scale,floor)
            history.append(step)
        air=np.stack(history[start:stop],axis=1)[:,:,0]
        buffer['rew'].append((refs[:,start:stop,0]-air).sum(1)/4000)
        buffer['cost'].append(np.zeros(len(x)))
    h=np.stack(history,axis=1)
    buffer['cost'][-1]=5*(h[:,:,1]-refs[:,:,1]).mean(1)
    b={k:np.asarray(v,dtype=np.float32) for k,v in buffer.items()}
    end=np.zeros_like(b['rew'])
    end[-1]=1
    for suffix, reward, val in [('r','rew','vr'),('c','cost','vc')]:
        following=np.concatenate([b[val][1:],np.zeros_like(b[val][:1])])
        b['adv_'+suffix],b['ret_'+suffix]=base.gae(b[reward],b[val],following,end,1.,.95)
    return b,h


def train(seed,smoke=False):
    dest=OUT/f'seed{seed}'
    if not smoke and (dest/'complete.npz').exists():
        return
    agent=new(seed)
    torch.manual_seed(1000+seed)
    rng=np.random.default_rng(seed)
    train_days,_,env,floor=base.world('raw')
    days=train_days[:81]
    model=joblib.load(base.ROOT/'e225/feedback.joblib')
    with np.load(base.ROOT/'e232/neutral.npz') as z:
        mask=np.isin(z['day'],days)
        eps=list(zip(z['day'][mask],z['member'][mask]))
        assert eps==[(day,m) for day in days for m in range(4)]
        refs=z['trace'][mask]
    logs, samples, checkpoint, probs=[],[],[],[]
    if not smoke:
        dest.mkdir(parents=True,exist_ok=True)
    for u in range(1,2 if smoke else CFG.n_updates+1):
        idx=rng.integers(len(eps),size=CFG.n_env)
        samples.append(idx)
        env.reset([eps[i] for i in idx])
        b,h=collect(agent,env,model,floor,refs[idx])
        flat={k:v.reshape(-1,*v.shape[2:]) for k,v in b.items()}
        if smoke:
            with torch.no_grad():
                logits=agent.pi(agent._t(flat['obs']))
                a=agent._t(flat['act']).long()
                expected=logits.log_softmax(1).gather(1,a).ravel().numpy()
            np.testing.assert_allclose(flat['logp'],expected,atol=1e-6)
            np.testing.assert_allclose(flat['logp'],-np.log(4),atol=1e-6)
            np.testing.assert_allclose(b['rew'].sum(0)*1000,base.metrics(refs[idx])[:,0]-base.metrics(h)[:,0],atol=.002)
            np.testing.assert_allclose(b['cost'][-1]/5,base.metrics(h)[:,1]-base.metrics(refs[idx])[:,1],atol=1e-6)
        info=agent.update(flat)
        cost=b['cost'][-1].mean().item()
        agent.pid.update(cost,CFG.cost_limit)
        agent.lagrg=agent.pid.get_lagrg()
        logs.append([cost/5,b['rew'].sum(0).mean()*1000,agent.lagrg,info['kl']])
        if u%20==0 or smoke:
            code,prob=tag(agent)
            checkpoint.append(code)
            probs.append(prob)
            if not smoke:
                (dest/'progress.txt').write_text(str(u)+'\n')
    assert np.isfinite(logs).all()
    if smoke:
        print('categorical per-sample likelihood, block reward and terminal daily cost verified',flush=True)
        return
    agent.save(dest/'last')
    tmp=dest/'complete.part.npz'
    np.savez_compressed(tmp,samples=samples,log=logs,codes=checkpoint,probability=probs)
    tmp.replace(dest/'complete.npz')
    print(seed,'complete',checkpoint[-1],flush=True)


if __name__=='__main__':
    train(0,True) if sys.argv[1]=='smoke' else train(int(sys.argv[1]))
