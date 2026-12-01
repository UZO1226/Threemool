"""Reconstruct paired policy commands along the frozen 0.8 and 0.9 trajectories."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e178"))
import closed_map as old

OUT = old.root / "e188/main"
SOURCE = old.root / "e187/main"
NH4 = [0, 11, 12]


@torch.no_grad()
def command(agent, obs):
    norm = agent._t(agent.obs_normalizer(obs))
    mean = agent.dist(norm).mean[:, 0].cpu().numpy().astype(float)
    return (mean + 1) * 4500


def trajectory(env, agent, source):
    with np.load(source) as z:
        air, used = z["air"], z["used"].astype(bool)
        obs = env.reset(list(zip(z["day"], z["member"])))
        history = []
        nh4, do = z["nh4"], z["do"]
        for t in range(95):
            history.append(obs.copy())
            obs, _, _, _, info = env.step(air[:, t] / 4500 - 1)
            np.testing.assert_allclose(info["air"], air[:, t], rtol=0, atol=1e-8)
            np.testing.assert_allclose(env.state[:, 0], nh4[:, t], rtol=0, atol=1e-8)
            np.testing.assert_allclose(env.state[:, 2:].max(1), do[:, t], rtol=0, atol=1e-8)
    return history, air, used


def run(seed):
    _, dates, envs = old.setup()
    assert len(dates) == 40 and dates[0] == "2021-10-01"
    for arm in ("full", "frozen"):
        agent = old.load(arm, seed)
        folder = OUT / arm / f"seed_{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        for (world, env), mode in product(envs.items(), ("on", "off")):
            dest = folder / f"{world}_{mode}.npz"
            source = SOURCE / arm / f"seed_{seed}"
            a, air8, flag8 = trajectory(env, agent, source/f"{world}_{mode}_800.npz")
            b, air9, flag9 = trajectory(env, agent, source/f"{world}_{mode}_900.npz")
            np.testing.assert_array_equal(a[0], b[0])
            outputs = {k:np.empty_like(air8) for k in ("u8","u9","swap_n","swap_rest")}
            for t,(x,y) in enumerate(zip(a,b)):
                n, rest = x.copy(), y.copy()
                n[:,NH4], rest[:,NH4] = y[:,NH4], x[:,NH4]
                for k,obs in zip(outputs,(x,y,n,rest)):
                    outputs[k][:,t] = command(agent,obs)
            for k, scale, air, flag in (("u8",.8,air8,flag8),("u9",.9,air9,flag9)):
                proposed = scale*np.clip(outputs[k],0,9000)
                np.testing.assert_allclose(proposed[~flag],air[~flag],rtol=0,atol=.001)
                assert not np.any((abs(proposed-air)>.001) & ~flag)
                if mode == "off":
                    assert not flag.any()
            np.testing.assert_array_equal(outputs["u8"][:,0], outputs["u9"][:,0])
            tmp = dest.with_suffix(".partial.npz")
            np.savez_compressed(tmp, **outputs)
            tmp.replace(dest)
            print("checked", arm, seed, world, mode,flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(run, range(8)))
