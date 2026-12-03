"""Allow unused hourly volume to expire without increasing the policy command."""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e1208"))
from budget import WORLDS, allowed_days, budget_table, old

OUT=Path(os.getenv("E1209_OUT",old.root/"e1209"))
TABLES=Path(os.getenv("E1209_TABLES",HERE))
ARMS=("full","frozen")


@torch.no_grad()
def rollout(env,episodes,agents,quotas):
    n=len(episodes)
    obs=env.reset(episodes*2).reshape(2,n,-1)
    values=np.empty((2,n,95,4))
    for t in range(95):
        if t%4==0:
            remaining=np.full((2,n),.99*quotas[t//4])
        proposed=np.stack([4500*(1+np.clip(agent.act_det(obs[a])[:,0].astype(float),-1,1))
                           for a,agent in enumerate(agents)])
        rate=np.minimum(proposed,4*np.maximum(0,remaining))
        obs,_,_,done,info=env.step(rate.ravel()/4500-1)
        actual=info["air"].reshape(2,n)
        obs=obs.reshape(2,n,-1)
        values[:,:,t]=np.stack([actual,env.state[:,0].reshape(2,n),
                                env.state[:,2:].max(1).reshape(2,n),proposed],axis=-1)
        remaining-=actual/4
        assert remaining.min()>=-1e-7
    assert done and np.isfinite(values).all()
    return values


def run(world):
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    _,records=old.load_development(None)
    train,quotas=budget_table(records)
    days=allowed_days()
    env=old.HistoryEnv({d:records[d] for d in days},old.fast.FastDynamics(old.WORLDS[world]/"surrogate.pkl"))
    episodes=[(d,m) for d in days for m in range(5)]
    for seed in range(8):
        agents=[old.load(a,seed) for a in ARMS]
        values=rollout(env,episodes,agents,quotas)
        tmp=OUT/f"{world}_{seed}.partial.npz"
        np.savez_compressed(tmp,values=values,arms=ARMS,days=days,train=train,quotas=quotas)
        tmp.replace(OUT/f"{world}_{seed}.npz")
        print("completed",world,seed,flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run,WORLDS))
