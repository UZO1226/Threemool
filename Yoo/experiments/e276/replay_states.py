"""Replay stored physical flows in the original sklearn plants and verify all five next-state channels."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e30"))
from darrow_env import BatchEnv, Dynamics, all_episodes, load_days


def replay(folder, world, plant, days, dates):
    identifiers = all_episodes(dates, 5)
    episodes, flows, states, times, observations, rows = [], [], [], [], [], []
    for i in range(4):
        path = folder / f"{world}_stratum{i}.npz"
        with np.load(path) as data:
            assert list(zip(data["day"], data["member"])) == identifiers
            np.testing.assert_array_equal(data["signs"], [1, -1])
            for sign in range(2):
                flows.append(data["supplied"][sign])
                states.append(data["next_state"][sign])
                times.append(data["time"])
                observations.append(data["branch_observation"])
                episodes.extend(identifiers)
        rows.append(dict(world=world, stratum=i, episodes=2*len(identifiers),
                         transitions=2*len(identifiers)*95, sha256=sha256(path.read_bytes()).hexdigest()))
    air, archived, start, at_branch = map(np.concatenate, (flows, states, times, observations))
    assert air.shape == (480,95) and archived.shape == (480,95,5)
    env = BatchEnv(days, plant)
    obs = env.reset(episodes)
    for t in range(env.T):
        take = start == t
        np.testing.assert_array_equal(obs[take], at_branch[take])
        # Preserve the recorded physical input exactly. Converting it to an action and
        # back would introduce rounding before it reaches the original sklearn model.
        zone = air[:, t, None] * env.x["frac"][:,t]
        env.state = plant.step(env.state, env.x["exo"][:,t], zone, env.prev_zone, env.member)
        np.testing.assert_array_equal(env.state, archived[:,t])
        env.prev_air, env.prev_zone, env.t = air[:,t], zone, t+1
        obs = env.obs()
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("paired", type=Path)
    parser.add_argument("seed", type=int, choices=range(10,15))
    args = parser.parse_args()
    original = args.results / "e139/main/prefix108/prepared"
    splits, days = load_days(original/"data.pkl")
    dates = splits["train"][:84:7]
    assert len(dates) == 12
    folder = args.paired / f"s{args.seed}"
    verified = []
    for world, model in (("raw", original/"surrogate.pkl"), ("refit", args.results/"e198/prefix108/surrogate.pkl")):
        verified.extend(replay(folder, world, Dynamics(model), days, dates))
        print(args.seed, world, "45,600 transitions checked against sklearn", flush=True)
    table = pd.DataFrame(verified).assign(seed=args.seed)
    assert table.transitions.sum() == 91200
    tmp = folder/"replay_states.tmp"
    table.to_csv(tmp,index=False)
    tmp.replace(folder/"replay_states.csv")
