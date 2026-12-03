"""Allocate a fixed hourly aeration volume using only current policy observations."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e1207"))
from replay import allowed_days, old

OUT = Path(os.getenv("E1208_OUT",old.root/"e1208"))
TABLES = Path(os.getenv("E1208_TABLES",HERE))
ARMS = ("uniform100","uniform99","full99","frozen99")
WORLDS = ("v11","past148")


def budget_table(records):
    split = json.loads((HERE.parent/"e30/data_manifest.json").read_text())["splits"]
    days = [d for i,d in enumerate(split["train"][:108]) if i//7 not in (3,7,11,15,19,23)]
    assert len(days)==84 and max(days)<min(allowed_days())
    rates = np.stack([np.clip(records[d]["air"][:95],0,9000) for d in days]).mean(0)
    return days, np.add.reduceat(.25*rates, np.arange(0,95,4))


def project(proposal, remaining, steps):
    low = np.maximum(0.,remaining-2250*(steps-1))
    high = np.minimum(2250.,remaining)
    return np.clip(proposal*.25,low,high)*4


@torch.no_grad()
def rollout(env, episodes, agents, quotas):
    n = len(episodes)
    obs = env.reset(episodes*4).reshape(4,n,-1)
    values = np.empty((4,n,95,4))
    for t in range(95):
        j = t//4
        size = min(4,95-4*j)
        if t%4==0:
            remaining = np.full((4,n),quotas[j])
            remaining[1:] *= .99
        base = 4*quotas[j]/size
        proposals = [np.full(n,base),np.full(n,.99*base)]
        for i,agent in enumerate(agents):
            a = agent.act_det(obs[i+2])[:,0].astype(float)
            proposals.append(4500*(np.clip(a,-1,1)+1))
        proposed = np.stack(proposals)
        rate = project(proposed,remaining,size-t%4)
        obs,_,_,done,info = env.step(rate.reshape(-1)/4500-1)
        obs = obs.reshape(4,n,-1)
        actual = info["air"].reshape(4,n)
        remaining -= actual*.25
        assert remaining.min()>=-1e-8
        if t%4==size-1:
            np.testing.assert_allclose(remaining,0,rtol=0,atol=1e-7)
        values[:,:,t] = np.stack([actual,env.state[:,0].reshape(4,n),
                                  env.state[:,2:].max(1).reshape(4,n),proposed],axis=-1)
    assert done and np.isfinite(values).all()
    return values


def run(world):
    torch.set_num_threads(1)
    old.base.DeviceConfig().select_device(-1)
    _, records = old.load_development(None)
    train, quotas = budget_table(records)
    days = allowed_days()
    env = old.HistoryEnv({d:records[d] for d in days},old.fast.FastDynamics(old.WORLDS[world]/"surrogate.pkl"))
    episodes = [(d,m) for d in days for m in range(5)]
    for seed in range(8):
        agents = [old.load(a,seed) for a in ("full","frozen")]
        values = rollout(env,episodes,agents,quotas)
        tmp=OUT/f"{world}_{seed}.partial.npz"
        np.savez_compressed(tmp,values=values,arms=ARMS,days=days,train=train,quotas=quotas)
        tmp.replace(OUT/f"{world}_{seed}.npz")
        print("completed",world,seed,flush=True)


if __name__=="__main__":
    np.testing.assert_equal(project(np.array([0,9000,0]),np.array([3000,100,75]),2),[3000,400,0])
    assert project(9000,75.,1)==300
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run,WORLDS))
