"""Evaluate fixed policy proposals on synchronized measured and replayed sensor rows."""
import os
from pathlib import Path
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1207"))
from replay import allowed_days, old

OUT = Path(os.environ.get("E1212_OUT", old.root / "e1212"))
TABLES = Path(os.environ.get("E1212_TABLES", HERE))
WORLDS = ("v11","past148")
ARMS = ("full","frozen","prior")
MASKS = ("sim","nh4_measured","other_measured","measured")
NH = [0,11,12]
OTHER = [1,2,3,4]


def replay(world, days, records):
    episodes = [(d,m) for d in days for m in range(5)]
    env = old.HistoryEnv({d:records[d] for d in days},old.fast.FastDynamics(old.WORLDS[world]/"surrogate.pkl"))
    obs = env.reset(episodes)
    measured = np.repeat(np.stack([records[d]["state"][:95] for d in days]),5,axis=0).astype(np.float32)
    sim = np.empty((len(episodes),95,13),np.float32)
    with np.load(old.root/f"e1210/{world}_0.npz") as source:
        np.testing.assert_equal(source["days"], days)
        ref = source["values"][-1,...,:3]
    for t in range(95):
        sim[:,t] = obs
        obs,_,_,done,info = env.step(env.historical_action())
        np.testing.assert_allclose(np.column_stack([info["air"],env.state[:,0],env.state[:,2:].max(1)]),ref[:,t],atol=1e-8,rtol=0)
    assert done
    real = sim.copy()
    real[:,:,:5] = measured
    for col,lag in ((11,1),(12,4)):
        real[:,:,col] = measured[:,:,0]-measured[:,np.maximum(0,np.arange(95)-lag),0]
    np.testing.assert_array_equal(real[:,0],sim[:,0])
    return sim,real


@torch.no_grad()
def proposals(agent, observations, prior=False):
    batches = []
    for batch in np.array_split(observations.reshape(-1,13),8):
        if prior:
            normalized = agent._t(agent.obs_normalizer(batch))
            action = agent.prior_action(normalized).clamp(-1,1).cpu().numpy()
        else:
            action = agent.act_det(batch)
        batches.append(4500*(np.asarray(action,dtype=float).ravel()+1))
    return np.concatenate(batches).reshape(observations.shape[:-1])


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    old.base.DeviceConfig().select_device(-1)
    torch.set_num_threads(1)
    days = allowed_days()
    _,records = old.load_development(None)
    for world in WORLDS:
        sim,real = replay(world, days, records)
        obs = np.stack([sim,sim,sim,real])
        obs[1][...,NH] = real[...,NH]
        obs[2][...,OTHER] = real[...,OTHER]
        np.savez_compressed(OUT/f"{world}_observations.npz",sim=sim,real=real,days=days)
        for seed in range(8):
            agents = [old.load(a,seed) for a in ARMS[:2]]
            result = np.stack([proposals(agent,obs) for agent in agents]+[proposals(agents[0],obs,True)])
            assert np.isfinite(result).all() and result.min()>=0 and result.max()<=9000
            np.testing.assert_allclose(result[:,:, :,0],np.repeat(result[:,:1,:,0],4,axis=1),atol=.02,rtol=0)
            filename = OUT/f"{world}_{seed}.npz"
            tmp = filename.with_suffix(".partial.npz")
            np.savez_compressed(tmp, commands=result, arms=ARMS, masks=MASKS, days=days)
            tmp.replace(filename)
            print(world,seed,flush=True)


if __name__=="__main__":
    main()
