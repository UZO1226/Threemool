"""Replay one intervention at several sizes using the exact e145 episode batch."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e144"))
import choices

ARMS = ("zero", "unit", "ten", "hundred", "original", "repeat")
REDUCTIONS = {"unit": 1., "ten": 10., "hundred": 100.}


def simulate(env, episodes, policy, start, lower, arm):
    obs = env.reset(episodes)
    air, states, winners = [], [], []
    for step in range(env.T):
        actions, win, _, _ = choices.proposals(policy, obs)
        action = actions[np.arange(len(obs)), win].copy()
        hit = start == step
        if arm in ("original", "repeat"):
            action[hit] = lower[hit]
        elif arm in REDUCTIONS:
            reduced = np.maximum(0, choices.old.action_to_air(action[hit]) - REDUCTIONS[arm])
            action[hit] = choices.old.air_to_action(reduced)
        obs, _, _, _, info = env.step(action)
        air.append(info["air"])
        states.append(env.state.copy())
        winners.append(win)
    return np.stack(air, axis=1), np.stack(states, axis=1), np.stack(winners, axis=1)


def run(out, prefix, seed):
    torch.set_num_threads(1)
    choices.base.DeviceConfig().select_device(-1)
    env, _, episodes, policy, ref_air, ref_states = choices.load(prefix, seed)
    assert policy.penalty == 0
    f = pd.read_csv(choices.ROOT / f"e194/p{prefix}_s{seed}.csv.gz", float_precision="round_trip")
    ids = f.episode.to_numpy()
    assert len(ids) == len(set(ids))
    start = np.full(len(episodes), -1)
    start[ids] = f.t
    lower = np.zeros(len(episodes))
    lower[ids] = f.action
    ref = choices.metrics(ref_air, ref_states)
    out.mkdir()
    tables = []
    for arm in ARMS:
        air, states, winners = simulate(env, episodes, policy, start, lower, arm)
        if arm == "zero":
            np.testing.assert_array_equal(air, ref_air)
            np.testing.assert_array_equal(states, ref_states)
            base_winners = winners
        if arm == "repeat":
            with np.load(out / "original.npz") as original:
                for k, v in (("air", air), ("states", states), ("winners", winners)):
                    np.testing.assert_array_equal(v, original[k])
        earlier = (np.arange(env.T) < start[:, None]) | (start[:, None] < 0)
        np.testing.assert_array_equal(air[earlier], ref_air[earlier])
        np.testing.assert_array_equal(states[earlier], ref_states[earlier])
        delta = (choices.metrics(air, states) - ref)[ids]
        if arm == "original":
            np.testing.assert_allclose(delta, f[["air_m3_day","nh4_min_day","excess_day","do_min_day"]], atol=1e-7, rtol=0)
        direct = (air[ids, f.t] - ref_air[ids, f.t]) / 4
        if arm in REDUCTIONS:
            np.testing.assert_allclose(direct, -np.minimum(REDUCTIONS[arm], ref_air[ids, f.t])/4, atol=1e-9, rtol=0)
        changed = (winners[ids] != base_winners[ids]) & (np.arange(env.T) > start[ids, None])
        lag = np.where(changed.any(axis=1), changed.argmax(axis=1)-start[ids], -1)
        tables.append(f[["episode","day","member","t"]].assign(arm=arm, initial=direct, air=delta[:,0],
                    nh=delta[:,1], do=delta[:,3], first_choice_lag=lag))
        np.savez_compressed(out / f"{arm}.npz", air=air, states=states, winners=winners)
    pd.concat(tables, ignore_index=True).to_csv(out / "events.csv.gz", index=False)
    print(prefix, seed, len(f), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prefix", type=int, choices=[108,148])
    parser.add_argument("seed", type=int, choices=range(10,15))
    args = parser.parse_args()
    run(args.root / f"p{args.prefix}_s{args.seed}", args.prefix, args.seed)
