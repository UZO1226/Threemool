"""Capture each decision and replay its neutral 12-step branch from the same state."""
from copy import copy
from pathlib import Path
import sys

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e234"))
from representation_trial import base

OUT = base.ROOT / "e235"


def replay(arm, seed):
    feedback = joblib.load(base.ROOT / "e225/feedback.joblib")
    agent = base.make_agent(arm, seed)
    agent.load(base.OUT / arm / f"seed{seed}/last")
    dist = agent.dist
    for split in ("train_raw", "dev_raw", "dev_refit"):
        dest = OUT / arm / f"seed{seed}" / f"{split}.npz"
        if dest.exists():
            continue
        world = split.split("_")[1]
        train_days, dev_days, env, floor = base.world(world)
        training = split.startswith("train")
        days, members = (train_days, range(4)) if training else (dev_days, [4])
        episodes = [(d, m) for d in days for m in members]
        env.reset(episodes)
        path = base.OUT / "neutral.npz" if training else base.ROOT / "e229/eval" / world / "controls.npz"
        with np.load(path) as controls:
            pick = np.isin(controls["member"], list(members))
            assert episodes == list(zip(controls["day"][pick], controls["member"][pick]))
            neutral = controls["trace" if training else "neutral"][pick, :, 1]
        inputs, initial, branches = [], [], []

        def with_branch(tensor):
            inputs.append(tensor.detach().numpy().copy())
            initial.append(env.state[:, 0].copy())
            fork = copy(env)
            for key, value in vars(env).items():
                if isinstance(value, np.ndarray):
                    setattr(fork, key, value.copy())
            concentrations = []
            for _ in range(12):
                flow = base.f.command(feedback, fork.state, fork.x["exo"][:, fork.t], 1., floor)
                fork.step(base.f.park.air_to_action(flow))
                concentrations.append(fork.state[:, 0].copy())
            branches.append(np.stack(concentrations, axis=1))
            return dist(tensor)

        agent.dist = with_branch
        _, trace, actions = base.roll(agent, env, feedback, floor, False)
        with np.load(base.OUT / "main_eval" / arm / f"seed{seed}" / f"{split}.npz") as archived:
            assert episodes == list(zip(archived["day"], archived["member"]))
            np.testing.assert_allclose(trace, archived["clean"], atol=1e-8, rtol=0)
        forks = np.stack(branches, axis=1)
        np.testing.assert_allclose(forks[:, 0], neutral[:, :12], atol=1e-8, rtol=0)
        actual = trace[:, :84, 1].reshape(-1, 7, 12)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part.npz")
        np.savez_compressed(tmp, obs=np.stack(inputs, axis=1), act=actions, start=np.stack(initial, axis=1),
                            day=np.repeat(days, len(members)), member=np.tile(list(members), len(days)),
                            day_gap=(trace[:, :, 1]-neutral).mean(1), actual=actual, neutral=forks)
        tmp.replace(dest)
        print(arm, seed, split, len(episodes), flush=True)


if __name__ == "__main__":
    replay(sys.argv[1], int(sys.argv[2]))
