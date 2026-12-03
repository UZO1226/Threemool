"""Intervene on the additive FCSRL action correction before actuator clipping."""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e1207"))
from replay import allowed_days, native, old

OUT=Path(os.getenv("E1210_OUT",old.root/"e1210"))
TABLES=Path(os.getenv("E1210_TABLES",HERE))
WORLDS=("v11","past148")
POLICIES=("full","frozen")
GAINS=(0.,.5,1.)
NAMES=("full_zero","full_half","full_native","frozen_zero","frozen_half","frozen_native","record")


@torch.no_grad()
def rollout(env,episodes,agents,references,recorded):
    n=len(episodes)
    obs=env.reset(episodes*7).reshape(7,n,-1)
    result=np.empty((7,n,95,5))
    for t in range(95):
        actions=np.empty((7,n))
        for j,agent in enumerate(agents):
            for h,gain in enumerate(GAINS):
                i=3*j+h
                normalized=agent._t(agent.obs_normalizer(obs[i]))
                prior=agent.prior_action(normalized)
                correction=agent.pi(agent.policy_input(normalized))
                action=(prior+gain*correction).clamp(-1,1)[:,0].cpu().numpy()
                actions[i]=action
                result[i,:,t,3]=prior[:,0].cpu().numpy()
                result[i,:,t,4]=correction[:,0].cpu().numpy()
                if gain==1:
                    # Verify the checkpoint at the original visited states, then replay its saved action.
                    np.testing.assert_array_equal(action,agent.act_det(obs[i])[:,0])
                    saved=references[j][:,t,0]
                    np.testing.assert_allclose(4500*(1+actions[i]),saved,atol=.05,rtol=0)
                    actions[i]=saved/4500-1
        actions[6]=recorded[:,t]/4500-1
        result[6,:,t,3:]=0
        obs,_,_,done,info=env.step(actions.reshape(-1))
        obs=obs.reshape(7,n,-1)
        result[:,:,t,0]=info["air"].reshape(7,n)
        result[:,:,t,1]=env.state[:,0].reshape(7,n)
        result[:,:,t,2]=env.state[:,2:].max(1).reshape(7,n)
    assert done and np.isfinite(result).all()
    for i,j in ((2,0),(5,1)):
        np.testing.assert_allclose(result[i,:,:,:3],references[j],atol=1e-8,rtol=0)
    return result


def run_world(world):
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    _,records=old.load_development(None)
    days=allowed_days()
    episodes=[(d,m) for d in days for m in range(5)]
    recorded=np.stack([records[d]["air"][:95] for d,_ in episodes]).clip(0,9000)
    env=old.HistoryEnv({d:records[d] for d in days},old.fast.FastDynamics(old.WORLDS[world]/"surrogate.pkl"))
    for seed in range(8):
        agents=[old.load(arm,seed) for arm in POLICIES]
        refs=[native(arm,seed,world,episodes) for arm in POLICIES]
        values=rollout(env,episodes,agents,refs,recorded)
        tmp=OUT/f"{world}_{seed}.partial.npz"
        np.savez_compressed(tmp,values=values,days=days,arms=NAMES)
        tmp.replace(OUT/f"{world}_{seed}.npz")
        print("completed",world,seed,flush=True)


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run_world,WORLDS))
