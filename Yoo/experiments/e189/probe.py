"""Replay both continuation rules from the same pre-onset e139 decisions."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e144"))
import choices


def probe(prefix, seed):
    env, _, episodes, policy, air, states = choices.load(prefix, seed)
    dates = sorted({day for day, _ in episodes})
    assert len(dates) == 40
    selected = [i for i, (day, member) in enumerate(episodes) if member == dates.index(day) % 5]
    assert len(selected) == len(dates)
    records = []
    for t in (8, 32, 56, 80):
        env.t = t
        env.state = states[:, t-1].copy()
        env.prev_air = air[:, t-1].copy()
        env.prev_zone = env.prev_air[:, None] * env.x["frac"][:, t-1]
        ids = np.array([i for i in selected if env.state[i, 0] <= 4])
        if not len(ids):
            continue
        actions, winner, _, _ = choices.proposals(policy, env.obs())
        np.testing.assert_array_equal(choices.old.action_to_air(actions[ids, winner[ids]]), air[ids, t])
        costs = {}
        for follow, agent in (("actor", policy.agent), ("selector", policy)):
            nh, do = choices.branch(env, env.dyn, ids.repeat(5), actions[ids].ravel(), agent)
            for name, counts in (("nh", nh), ("do", do)):
                costs[follow, name] = counts.reshape(len(ids), 5, 5)
        row = np.arange(len(ids))
        executed = (row, winner[ids], env.member[ids])
        np.testing.assert_array_equal(costs["selector","nh"][executed], (states[ids,t:t+4,0]>4).sum(1))
        np.testing.assert_array_equal(costs["selector","do"][executed], (states[ids,t:t+4,2:].max(2)>2).sum(1))
        flat = pd.DataFrame({"prefix":prefix, "seed":seed, "day":np.repeat([episodes[i][0] for i in ids],5),
                             "step":t, "candidate":np.tile(np.arange(5),len(ids)), "action":actions[ids].ravel()})
        for (follow, name), counts in costs.items():
            flat[follow+"_"+name] = counts.sum(2).ravel()
        records.append(flat)
    return pd.concat(records, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    choices.base.DeviceConfig().select_device(-1)
    tables = []
    for prefix in (108,148):
        for seed in range(10,15):
            tables.append(probe(prefix,seed))
            print(prefix,seed,len(tables[-1]),flush=True)
    with args.output.open("x") as output:
        pd.concat(tables).to_csv(output,index=False)
