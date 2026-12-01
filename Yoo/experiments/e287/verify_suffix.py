"""Rebuild the visited-prefix suffix from the original Park guard and executed prefix choices."""
import argparse
from pathlib import Path

import numpy as np
import torch

from day_costs import HistoricalStudy, PROJECT, park
from darrow_env import AIR_MAX


@torch.no_grad()
def verify(root, seed, world, source_path=None):
    study = HistoricalStudy(seed,root/PROJECT)
    episodes = park.choices.old.all_episodes(study.dates["fit"],5)
    start = 12
    if source_path is None:
        source_path = study.out/f"training_{world}_visited.npz"
    with np.load(source_path) as f:
        mask = f["step"] == start
        np.testing.assert_array_equal(f["day"][mask],[d for d,_ in episodes])
        np.testing.assert_array_equal(f["member"][mask],[m for _,m in episodes])
        short, long, volume = (f[k][mask] for k in ("short","day_cost","volume"))
    old = root/"e286_paired_profiles"/f"s{seed}/fit"/world/"soft_actor.npz"
    with np.load(old) as f:
        prefix = f["scale"][:,:start] / 1000.
        old_air = f["air"][:,:start]
    env = study.envs[world]
    for option, pair in ((0,(1.,1.)), (3,(.8,1.1))):
        obs = env.reset(episodes)
        guard = park.brake(study.forecast)
        total = np.zeros((len(episodes),4))
        prefix_volume = np.zeros(len(episodes))
        for t in range(env.T):
            actor = study.agent.act_det(obs)[:,0]
            if t < start:
                scale = prefix[:,t]
            else:
                j = t-start
                scale = np.full(len(actor),pair[j//6] if j<12 else 1.)
            changed = scale != 1.
            if changed.any():
                scaled = np.clip(park.action_to_air(actor[changed])*scale[changed],0.,AIR_MAX)
                actor = actor.copy()
                actor[changed] = park.air_to_action(scaled)
            command,_ = guard(obs,actor,env)
            obs,_,_,_,info = env.step(command)
            if t < start:
                np.testing.assert_array_equal(info["air"],old_air[:,t])
                prefix_volume += .25*info["air"]
            else:
                nh = env.state[:,0]
                oxygen = env.state[:,2:].max(1)
                total += np.column_stack([.25*info["air"],15*(nh>4.),15*(oxygen>2.),nh])
                if t == start+23:
                    np.testing.assert_allclose(total,short[:,option],atol=1e-9,rtol=0)
        np.testing.assert_allclose(total,long[:,option],atol=1e-9,rtol=0)
        if option == 0:
            np.testing.assert_allclose(prefix_volume+total[:,0],volume,atol=1e-9,rtol=0)
    print(seed,world,"120 full visited-prefix branches and their short physical costs verified",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    p.add_argument("world",choices=("raw","refit"))
    a=p.parse_args()
    verify(a.root,a.seed,a.world)
