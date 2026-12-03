"""Evaluate residual feedback with a day-start NH4 reference in the closed loop."""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e1207'))
from replay import old, allowed_days

OUT = Path(os.environ.get('E1214_OUT',old.root/'e1214'))
TABLES = Path(os.environ.get('E1214_TABLES',HERE))
BASELINE = old.root/'e1210'
WORLDS = ('v11','past148')
ARMS = ('full','frozen')
NH = [0,11,12]


@torch.no_grad()
def rollout(env,agents,episodes):
    n = len(episodes)
    obs = env.reset(episodes*2).reshape(2,n,13)
    initial = obs[:,:,NH].copy()
    assert np.all(initial[:,:,1:]==0)
    path = np.empty((2,n,95,6))
    for t in range(95):
        actions = []
        for i,agent in enumerate(agents):
            ref = obs[i].copy()
            ref[:,NH] = initial[i]
            current = agent._t(agent.obs_normalizer(obs[i]))
            reference = agent._t(agent.obs_normalizer(ref))
            p = agent.prior_action(current)
            r = agent.pi(agent.policy_input(current))
            r0 = agent.pi(agent.policy_input(reference))
            a = (p+(r+r0)*.5).clamp(-1,1).cpu().numpy()[:,0]
            if t==0:
                np.testing.assert_array_equal(a,agent.act_det(obs[i])[:,0])
            actions.append(a)
            for j,value in enumerate((p,r,r0)):
                path[i,:,t,3+j] = value.cpu().numpy()[:,0]
        obs,_,_,done,info = env.step(np.concatenate(actions))
        obs = obs.reshape(2,n,13)
        path[:,:,t,:3] = np.stack([info['air'],env.state[:,0],env.state[:,2:].max(1)],axis=-1).reshape(2,n,3)
    assert done and np.isfinite(path).all()
    return path


def run_world(world):
    old.base.DeviceConfig().select_device(-1)
    torch.set_num_threads(1)
    days = allowed_days()
    _,records = old.load_development(None)
    episodes = [(d,m) for d in days for m in range(5)]
    env = old.HistoryEnv({d:records[d] for d in days},old.fast.FastDynamics(old.WORLDS[world]/'surrogate.pkl'))
    for seed in range(8):
        path = rollout(env,[old.load(a,seed) for a in ARMS],episodes)
        dest = OUT/f'{world}_{seed}.npz'
        temp = dest.with_suffix('.partial.npz')
        np.savez_compressed(temp,values=path,days=days,arms=ARMS)
        temp.replace(dest)
        print(world, seed, flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run_world,WORLDS))
