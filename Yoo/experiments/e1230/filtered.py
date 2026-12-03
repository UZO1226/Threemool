"""Replay FCSRL with a causal two-sample average of its additive residual."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1207'))
from replay import old, allowed_days

OUT = Path(os.getenv('E1230_OUT',old.root/'e1230'))
TABLES = Path(os.getenv('E1230_TABLES',HERE))
ARMS = ('full','frozen')
WORLDS = ('v11','past148')


def smooth(current, previous):
    return current if previous is None else 0.5*(current+previous)


@torch.no_grad()
def rollout(env, agents, episodes):
    count = len(episodes)
    obs = env.reset(episodes*len(agents)).reshape(len(agents),count,13)
    previous = [None for agent in agents]
    path = np.empty((len(agents),count,95,5))
    for t in range(95):
        actions = []
        for i,agent in enumerate(agents):
            x = agent._t(agent.obs_normalizer(obs[i]))
            prior = agent.prior_action(x)
            residual = agent.pi(agent.policy_input(x))
            action = (prior+smooth(residual,previous[i])).clamp(-1,1).cpu().numpy()[:,0]
            if t==0:
                np.testing.assert_array_equal(action,agent.act_det(obs[i])[:,0])
            actions.append(action)
            path[i,:,t,3] = prior.cpu().numpy()[:,0]
            path[i,:,t,4] = residual.cpu().numpy()[:,0]
            previous[i] = residual
        obs,_,_,done,info = env.step(np.concatenate(actions))
        path[:,:,t,:3] = np.stack([info['air'], env.state[:,0],env.state[:,2:].max(1)],axis=-1).reshape(len(agents),count,3)
        obs = obs.reshape(len(agents),count,13)
    assert done and np.isfinite(path).all()
    return path


def run_world(world):
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    days = allowed_days()
    _,records = old.load_development(None)
    episodes = [(d,m) for d in days for m in range(5)]
    env = old.HistoryEnv({d:records[d] for d in days},old.fast.FastDynamics(old.WORLDS[world]/'surrogate.pkl'))
    for seed in range(8):
        agents = [old.load(a,seed) for a in ARMS]
        path = rollout(env,agents,episodes)
        target = OUT/f'{world}_{seed}.npz'
        temp = target.with_suffix('.partial.npz')
        np.savez_compressed(temp,values=path,days=days,arms=ARMS)
        temp.replace(target)
        print(world,seed,flush=True)


if __name__=='__main__':
    assert smooth(1,None)==1 and smooth(1,1)==1 and smooth(1,-1)==0
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run_world,WORLDS))
