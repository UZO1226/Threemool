"""Label each decision with the difference between two fixed feedback trajectories."""
from copy import copy
from pathlib import Path
import sys
from unittest.mock import patch

import joblib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e239"))
import compensation as cp

base = cp.base
OUT = base.ROOT / "e241"


def advance(env, model, scale, floor):
    flow = cp.it.limited(model, env.state, env.x["exo"][:, env.t], scale, floor)
    obs, _, _, _, info = env.step(base.f.park.air_to_action(flow))
    return obs, np.column_stack((info["air"], env.state[:, 0], env.state[:, 2:].max(1)))


def response(env, model, scale, floor):
    fork = copy(env)
    for name, value in vars(env).items():
        if isinstance(value, np.ndarray):
            setattr(fork, name, value.copy())
    return np.stack([advance(fork, model, scale, floor)[1][:, :2] for _ in range(12)], axis=1)


def replay(world, arm, smoke=False):
    train, dev, env, floor = base.world(world)
    model = joblib.load(base.ROOT / "e225/feedback.joblib")
    agent = base.make_agent("full" if arm == "full" else "ppo", 8)
    if arm == "full":
        agent.load(base.ROOT / "e234/full/seed8/last")
    for split, days in (("train", train), ("dev", dev)):
        if smoke:
            days = days[:1]
        episodes = [(d,m) for d in days for m in range(5)]
        obs = env.reset(episodes)
        history = [obs[:,0].copy() for _ in range(4)]
        features, branches, trajectory = [], [], []
        for stage in range(7):
            x = np.column_stack((obs, obs[:,0]-history[-1], obs[:,0]-history[0]))
            features.append(x)
            branches.append(np.stack([response(env, model, scale, floor) for scale in (1., .9)], axis=1))
            scale = 1.
            if arm == "full":
                with torch.no_grad():
                    obs_norm = agent._t(agent.obs_normalizer(x).astype("float32"))
                    residual = agent.dist(obs_norm).mean.clamp(-1,1).numpy()[:,0]
                scale = np.clip(1+.3*residual+np.zeros(len(residual)), .7, 1.3)
            for step in range(stage*12, 95 if stage == 6 else (stage+1)*12):
                history = [*history[1:], obs[:,0].copy()]
                obs, trace = advance(env, model, scale if step<84 else 1., floor)
                trajectory.append(trace)
        main = np.stack(trajectory, axis=1)
        env.reset(episodes)
        if arm == "full":
            with patch.object(base.f, "command", cp.it.limited):
                _, check, _ = base.roll(agent, env, model, floor, False, multiplier_noise=np.zeros((len(episodes),7)))
        else:
            check = cp.rule_roll(env, model, floor, -np.inf, np.zeros((len(episodes),7)), cp.capped)
        np.testing.assert_allclose(main, check, atol=1e-8, rtol=0)
        if smoke:
            return
        data = np.stack(branches, axis=1)
        if arm == "neutral":
            np.testing.assert_allclose(data[:,:,0,:,1].reshape(-1,84), main[:,:84,1], atol=1e-8,rtol=0)
        dest = OUT / f"{world}_{split}_{arm}.npz"
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp = dest.with_suffix(".part.npz")
        np.savez_compressed(tmp, obs=np.stack(features,axis=1), branches=data, main=main,
                            day=[d for d,_ in episodes], member=[m for _,m in episodes])
        tmp.replace(dest)
        print(world,split,arm,len(episodes),"complete",flush=True)


if __name__ == "__main__":
    replay(sys.argv[1],sys.argv[2],smoke="smoke" in sys.argv[3:])
