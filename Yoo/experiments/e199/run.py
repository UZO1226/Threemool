"""Sweep five fixed air prices in frozen DARROW closed-loop policies."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e144"))
import choices

PRICES = (-500, -125, 0, 125, 500)  # Thousandths of score per normalized action.
SCALES = (800, 900, 1000, 1100, 1250)


def priced(policy, obs, actor, price):
    candidates = np.clip(actor[:, None] + choices.study.OFFSETS, -1, 1)
    features = np.column_stack((np.repeat(obs, candidates.shape[1], axis=0), candidates.ravel()))
    risk = policy.risk.predict(features).sum(axis=1).reshape(candidates.shape)
    score = risk + price / 1000 * (candidates - actor[:, None])
    return candidates[np.arange(len(actor)), score.argmin(axis=1)]


def simulate(env, episodes, policy, arm, value):
    obs = env.reset(episodes)
    trace = {key: [] for key in ("air", "nh4", "max_do")}
    for t in range(env.T):
        actor = policy.agent.act_det(obs)[:, 0]
        if arm == "actor":
            command = choices.old.scale(actor, value)
        else:
            command = priced(policy, obs, actor, value)
            if t == 0:
                low = priced(policy, obs, actor, PRICES[0])
                high = priced(policy, obs, actor, PRICES[-1])
                assert np.all((low >= command) & (command >= high))
                if value == 0:
                    np.testing.assert_array_equal(command, policy.act_det(obs)[:, 0])
            if arm == "high_cut":
                command = np.where((obs[:, 0] > 4) & (command < actor), actor, command)
        obs, _, _, done, info = env.step(command)
        trace["air"].append(info["air"].copy())
        trace["nh4"].append(env.state[:, 0].copy())
        trace["max_do"].append(env.state[:, 2:].max(axis=1))
    assert done
    return {key: np.stack(values, axis=1) for key, values in trace.items()}


def run(out, prefix, seed, model):
    torch.set_num_threads(1)
    choices.base.DeviceConfig().select_device(-1)
    env, _, episodes, policy, _, _ = choices.load(prefix, seed)
    source = choices.ROOT / "e192"
    if model == "refit":
        source = choices.ROOT / "e198/refit"
        env.dyn = choices.trial.fast.FastDynamics(choices.ROOT / f"e198/prefix{prefix}/surrogate.pkl")
    dest = out / model / f"p{prefix}_s{seed}"
    dest.mkdir(parents=True)
    for arm in ("selector", "high_cut", "actor"):
        for value in (SCALES if arm == "actor" else PRICES):
            data = simulate(env, episodes, policy, arm, value)
            if value == (1000 if arm == "actor" else 0):
                with np.load(source / dest.name / (arm + ".npz")) as frozen:
                    for key, arr in data.items():
                        np.testing.assert_array_equal(arr, frozen[key])
            if model == "raw" and arm == "actor":
                f = choices.ROOT / f"e139/main/prefix{prefix}/evaluated/seed_{seed}/base_{value}.npz"
                with np.load(f) as baseline:
                    np.testing.assert_array_equal(baseline["air"], data["air"])
                    np.testing.assert_array_equal(baseline["states"][:, :, 0], data["nh4"])
                    np.testing.assert_array_equal(baseline["states"][:, :, 2:].max(axis=2), data["max_do"])
            np.savez_compressed(dest / f"{arm}_{value}.npz", **data,
                                day=[day for day, _ in episodes], member=env.member)
    print(model, prefix, seed, "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("prefix", type=int, choices=(108, 148))
    parser.add_argument("seed", type=int, choices=range(10, 15))
    parser.add_argument("model", choices=("raw", "refit"))
    args = parser.parse_args()
    run(args.out, args.prefix, args.seed, args.model)
