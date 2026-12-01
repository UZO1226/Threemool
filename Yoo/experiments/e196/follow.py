"""Keep the first action fixed and replace the policy only after that action."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e195"))
import branch

choices = branch.choices
SIZES = ("zero", "unit", "ten", "hundred", "original")
TEMPERATURE = .025


def weighted_mean(actions, risk):
    weights = np.exp(-(risk - risk.min(axis=1, keepdims=True)) / TEMPERATURE)
    return (weights * actions).sum(axis=1) / weights.sum(axis=1)


def run_policy(env, episodes, policy, start, lower, rule, size):
    obs = env.reset(episodes)
    steps_air, steps_state = [], []
    ids = np.arange(len(episodes))
    for step in range(env.T):
        actor = policy.agent.act_det(obs)
        candidates = np.clip(actor + choices.study.OFFSETS, -1, 1)
        inputs = np.column_stack((np.repeat(obs, 5, axis=0), candidates.ravel()))
        risk = policy.risk.predict(inputs).sum(axis=1).reshape(candidates.shape)
        hard = candidates[ids, risk.argmin(axis=1)]
        follow = (start >= 0) & (step > start)
        next_cmd = actor[:, 0] if rule == "actor" else weighted_mean(candidates, risk)
        cmd = np.where(follow, next_cmd, hard)
        hit = start == step
        if size == "original":
            cmd[hit] = lower[hit]
        elif size in branch.REDUCTIONS:
            rates = choices.old.action_to_air(cmd[hit])
            cmd[hit] = choices.old.air_to_action(np.maximum(0, rates - branch.REDUCTIONS[size]))
        obs, _, _, _, info = env.step(cmd)
        steps_air.append(info["air"])
        steps_state.append(env.state.copy())
    return np.stack(steps_air, axis=1), np.stack(steps_state, axis=1)


def run(directory, prefix, seed):
    directory.mkdir()
    torch.set_num_threads(1)
    choices.base.DeviceConfig().select_device(-1)
    env, _, episodes, policy, _, _ = choices.load(prefix, seed)
    assert policy.penalty == 0
    folder = f"p{prefix}_s{seed}"
    f = pd.read_csv(choices.ROOT / "e194" / (folder+".csv.gz"), float_precision="round_trip")
    ids = f.episode.to_numpy()
    start = np.full(len(episodes), -1)
    start[ids] = f.t
    lower = np.zeros(len(episodes))
    lower[ids] = f.action
    fixed = (np.arange(env.T) <= start[:, None]) | (start[:, None] < 0)
    rows = []
    for rule in ("hard", "weighted", "actor"):
        for size in SIZES:
            with np.load(choices.ROOT / "e195" / folder / (size+".npz")) as source:
                if rule == "hard":
                    air, states = source["air"], source["states"]
                else:
                    air, states = run_policy(env, episodes, policy, start, lower, rule, size)
                    np.testing.assert_array_equal(air[fixed], source["air"][fixed])
                    np.testing.assert_array_equal(states[fixed], source["states"][fixed])
                    np.savez_compressed(directory/f"{rule}_{size}.npz", air=air, states=states)
            metrics = choices.metrics(air, states)[ids]
            if size == "zero":
                base = metrics.copy()
            delta = metrics-base
            rows.append(f[["episode","day","member","t"]].assign(rule=rule,size=size,air=delta[:,0],
                        nh=delta[:,1],do=delta[:,3],actual_air=metrics[:,0],actual_nh=metrics[:,1],actual_do=metrics[:,3]))
    pd.concat(rows,ignore_index=True).to_csv(directory/"events.csv.gz",index=False)
    print(prefix, seed, len(f), flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("prefix",type=int,choices=[108,148])
    parser.add_argument("seed",type=int,choices=range(10,15))
    args=parser.parse_args()
    run(args.out/f"p{args.prefix}_s{args.seed}",args.prefix,args.seed)
