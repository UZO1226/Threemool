"""Train and replay seven block decisions above the fixed e225 feedback controller."""
from pathlib import Path
import argparse
import json
import sys

import joblib
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e228'))
from replay_day import f, simulate, metrics
from ppo_lag import PPOLagAgent, RunningNorm, gae
from ppo_fcsrl import PPOFCSRLAgent, RepresentationConfig, feasibility_targets
from ppo_config import PPOConfig

ROOT=Path('/home/jio/fcsrl_src/results')
OUT=ROOT/'e229'
CONFIG=PPOConfig(n_env=32,horizon=7,total_steps=5376,n_chunks=1,update_epochs=6,
                 minibatch_size=112,gamma=1.,init_log_std=-.8,cost_limit=.1,
                 pid_kp=2.,pid_ki=.2,pid_kd=.1)
ALLOW=np.array([.05+1e-12,0.,0.])


def make_agent(arm,seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    a=(PPOLagAgent(13,1,config=CONFIG) if arm=='ppo' else
       PPOFCSRLAgent(13,1,config=CONFIG,repr_config=RepresentationConfig(frozen=arm=='frozen')))
    with torch.no_grad():
        a.pi[-1].weight.zero_()
        a.pi[-1].bias.zero_()
    a.obs_normalizer.load(json.loads((OUT/'normalizer.json').read_text()))
    return a


def world(w,exact=False):
    dev,env,floor=f.inputs(ROOT,w,exact)
    split,data=f.dataset(ROOT)
    train=split['train']
    assert len(train)==108 and len(dev)==34 and max(train)<min(dev)
    return train,dev,env.__class__({d:data[d] for d in train+dev},env.dyn),floor


def prepare():
    OUT.mkdir(exist_ok=True)
    train,dev,env,floor=world('raw')
    model=joblib.load(ROOT/'e225/feedback.joblib')
    eps=[(d,m) for d in train for m in range(4)]
    env.reset(eps)
    trace=simulate(env,floor,model,np.ones((len(eps),1,8)))[0][:,0]
    np.savez_compressed(OUT/'neutral.npz',day=[d for d,m in eps],member=env.member,trace=trace)
    norm=RunningNorm(13)
    for d in train:
        row=env.day_data[d]
        t=np.arange(0,84,12)
        s=row['state']
        ex=row['exo'][t]
        prev=row['air'][np.maximum(t-1,0)]
        obs=np.c_[s[t],ex[:,0]/1000,ex[:,1]/10,ex[:,2:4],ex[:,4]/50,prev/9000,
                  s[t,0]-s[np.maximum(t-1,0),0],s[t,0]-s[np.maximum(t-4,0),0]]
        norm.update(obs)
    (OUT/'normalizer.json').write_text(json.dumps(norm.state()))
    agent=make_agent('ppo',0)
    env.reset(eps[:8])
    _,hist,acts=roll(agent,env,model,floor,train=False)
    np.testing.assert_array_equal(acts,0.)
    np.testing.assert_allclose(hist,trace[:8],atol=1e-8,rtol=0)
    print('preflight passed, zero residual reproduces neutral for full days',flush=True)


def roll(agent,env,model,floor,train,reference=None,multiplier_noise=None):
    buffer={k:[] for k in ('obs','obs_next','act','act_exec','logp','vr','vc','rew','cost')}
    obs=env.obs()
    lag=[obs[:,0].copy() for _ in range(4)]
    trace=[]; actions=[]
    def features():
        return agent.obs_normalizer(np.c_[obs,obs[:,0]-lag[-1],obs[:,0]-lag[0]]).astype('float32')
    for block in range(7):
        x=features()
        with torch.no_grad():
            t=agent._t(x)
            dist=agent.dist(t)
            raw=dist.sample() if train else dist.mean
            action=raw.clamp(-1,1).numpy()
            if train:
                vr,vc=agent.values(t)
                for k,v in [('obs',x),('act',raw.numpy()),('act_exec',action),
                            ('vr',vr.numpy()),('vc',vc.numpy()),('logp',dist.log_prob(raw).sum(-1).numpy())]:
                    buffer[k].append(v)
        actions.append(action[:,0])
        start=block*12
        stop=start+12 if block<6 else 95
        multiplier=1+.3*action[:,0]
        if multiplier_noise is not None:
            multiplier=np.clip(multiplier+multiplier_noise[:,block],.7,1.3)
        for step in range(start,stop):
            scale=multiplier if step<84 else 1.
            flow=f.command(model,env.state,env.x['exo'][:,step],scale,floor)
            lag=[*lag[1:],obs[:,0].copy()]
            obs,_,_,done,info=env.step(f.park.air_to_action(flow))
            trace.append(np.c_[info['air'],env.state[:,0],env.state[:,2:].max(1)])
        if train:
            buffer['obs_next'].append(features())
            used=np.stack(trace[start:stop],axis=1)[:,:,0]
            buffer['rew'].append((reference[:,start:stop,0]-used).sum(1)/4000)
            cost=np.zeros(len(obs))
            if done:
                gap=metrics(np.stack(trace,axis=1))[:,1:]-metrics(reference)[:,1:]
                cost=(gap>ALLOW).any(axis=1).astype(float)
            buffer['cost'].append(cost)
    assert done and env.t==95
    return buffer,np.stack(trace,axis=1),np.array(actions).T


def train_agent(arm,seed,terminal_cost=None):
    dest=OUT/arm/f'seed{seed}'
    if (dest/'complete.json').exists():
        return
    dest.mkdir(parents=True,exist_ok=True)
    agent=make_agent(arm,seed)
    torch.manual_seed(1000+seed)
    rng=np.random.default_rng(seed)
    train,_,env,floor=world('raw')
    model=joblib.load(ROOT/'e225/feedback.joblib')
    with np.load(OUT/'neutral.npz') as z:
        refs=z['trace']
        eps=list(zip(z['day'],z['member']))
        assert eps==[(d,m) for d in train for m in range(4)]
    log=[]; samples=[]
    for update in range(CONFIG.n_updates):
        ids=rng.integers(len(eps),size=CONFIG.n_env)
        samples.append(ids)
        env.reset([eps[i] for i in ids])
        b,h,_=roll(agent,env,model,floor,True,refs[ids])
        if terminal_cost is not None:
            b['cost'][-1]=terminal_cost(h,refs[ids])
        b={k:np.asarray(v,dtype='float32') for k,v in b.items()}
        end=np.zeros_like(b['cost']);end[-1]=1
        for suffix,reward,val in [('r','rew','vr'),('c','cost','vc')]:
            nxt=np.concatenate([b[val][1:],np.zeros_like(b[val][:1])])
            b['adv_'+suffix],b['ret_'+suffix]=gae(b[reward],b[val],nxt,end,1.,.95)
        # All seven decisions cover a complete finite episode. Terminal bootstrap is zero.
        if arm!='ppo':
            b['feasi']=feasibility_targets(b['cost'],np.zeros_like(end),end,end,.9)
        daily_cost=b['cost'][-1].mean().item()
        stats=agent.update({k:v.reshape(-1,*v.shape[2:]) for k,v in b.items()})
        agent.pid.update(daily_cost,CONFIG.cost_limit)
        agent.lagrg=agent.pid.get_lagrg()
        stats.update(update=update+1,lag=agent.lagrg,cost=daily_cost,
                     sampled_saving_m3=float(b['rew'].sum(0).mean()*1000))
        assert np.isfinite(list(stats.values())).all()
        log.append(stats)
        (dest/'training.json').write_text(json.dumps(log))
    agent.save(dest/'last')
    np.save(dest/'sampled.npy',samples)
    (dest/'complete.json').write_text(json.dumps(dict(arm=arm,seed=seed,steps=len(log)*CONFIG.n_env*95,decisions=len(log)*CONFIG.n_env*7)))
    print(arm,seed,'training complete',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('arm',choices=['prepare','ppo','full','frozen'])
    p.add_argument('seed',type=int,nargs='?',default=0)
    a=p.parse_args()
    if a.arm=='prepare':prepare()
    else:train_agent(a.arm,a.seed)
