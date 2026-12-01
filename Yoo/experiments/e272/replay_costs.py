"""Rebuild every training cost, including the last transition, with the fitted sklearn plants."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"e30"))
from darrow_env import BatchEnv, Dynamics, load_days


def replay(seed, folder, world, plant, days, dates):
    names = ["baseline", *(f"pair{i}" for i in range(4))]
    observed, supplied, costs, episodes, digests = [], [], [], [], []
    original = [(d,m) for d in dates for m in range(5)]
    for name in names:
        path = folder/f"s{seed}/{world}_{name}.npz"
        digests.append(sha256(path.read_bytes()).hexdigest())
        with np.load(path) as f:
            ids = list(zip(f["day"], f["member"]))
            assert ids == (original if name=="baseline" else original*2)
            observed.append(f["observations"])
            supplied.append(f["air"])
            costs.append(f["costs"])
            episodes.extend(ids)
    obs, air, recorded = map(np.concatenate, (observed,supplied,costs))
    env = BatchEnv(days,plant)
    current = env.reset(episodes)
    assert air.shape == (540,95) and env.T == air.shape[1]
    for t in range(env.T):
        np.testing.assert_array_equal(current, obs[:,t])
        # The saved flow is the actual plant input. A numeric action round trip can perturb it.
        env.prev_air = air[:,t]
        zone = env.prev_air[:,None]*env.x["frac"][:,t]
        env.state = plant.step(env.state,env.x["exo"][:,t],zone,env.prev_zone,env.member)
        env.prev_zone = zone
        env.t = t+1
        expected = np.column_stack([env.prev_air*.25,15*(env.state[:,0]>4),15*(env.state[:,2:].max(axis=1)>2)])
        np.testing.assert_array_equal(expected, recorded[:,t])
        current = env.obs()
    return [dict(seed=seed,world=world,trajectory=name,sha256=digest,
                 episodes=len(array),transitions=array.shape[0]*array.shape[1])
            for name,digest,array in zip(names,digests,observed)]


def main(results,folder):
    base=results/"e139/main/prefix108/prepared"
    split, days = load_days(base/"data.pkl")
    dates = split["train"][:84:7]
    assert len(dates)==12
    rows = []
    for world,file in (("raw",base/"surrogate.pkl"),("refit",results/"e198/prefix108/surrogate.pkl")):
        plant = Dynamics(file)
        for seed in range(10,15):
            rows.extend(replay(seed,folder,world,plant,days,dates))
            print(seed,world,"51,300 transitions verified",flush=True)
    table=pd.DataFrame(rows)
    assert table.transitions.sum()==513000
    temp=folder/"replay_costs.tmp"
    table.to_csv(temp,index=False)
    temp.replace(folder/"replay_costs.csv")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    parser.add_argument("folder",type=Path)
    args=parser.parse_args()
    main(args.results,args.folder)
