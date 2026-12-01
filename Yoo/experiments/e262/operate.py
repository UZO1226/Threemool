"""Run unlimited, upward-limited and bidirectionally limited proposals with the same guard."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e257"))
from delayed import ROOT, park


def proposal(action, previous, up, down):
    original = park.action_to_air(action)
    clipped = np.minimum(original, previous + up)
    if down is not None:
        clipped = np.maximum(clipped, previous - down)
    changed = clipped != original
    command = np.asarray(action, dtype=float).copy()
    command[changed] = park.air_to_action(clipped[changed])
    return command, original


def run(out, period, seed, world, probe):
    support = pd.read_csv(out / "support.csv")
    assert support.groupby("seed").passed.all().sum() >= 4
    limits = pd.read_csv(out / "limits.csv", float_precision="round_trip").iloc[0]
    torch.set_num_threads(1)
    choices = park.choices
    choices.base.DeviceConfig().select_device(-1)
    _, _, _, policy, _, _ = choices.load(108, seed)
    folders = ROOT / "e139/main"
    prefix = 108 if period == "early" else 148
    split, days = choices.folds.load_days(folders / f"prefix{prefix}/prepared/data.pkl")
    episodes = choices.old.all_episodes(split["val"], 5)
    train = folders / "prefix108/prepared/surrogate.pkl"
    plant = train if world == "raw" else ROOT / "e198/prefix108/surrogate.pkl"
    env = choices.trial.fast.BatchEnv(days, choices.trial.fast.FastDynamics(plant))
    pred = choices.trial.fast.Dynamics(train)
    for row in pred.models:
        for j, tree in enumerate(row):
            row[j] = park.LeafTable(tree)
    base_path = (ROOT / "e201" / world / f"p108_s{seed}" / "shield_actor_1000.npz" if period == "early"
                 else ROOT / "e260_cross/c108_p108" / world / f"s{seed}_1000.npz")
    with np.load(base_path) as f:
        base = dict(f)
    assert list(zip(base["day"], base["member"])) == list(episodes)
    steps = 7 if probe else env.T
    # Reuse the full actor batch used to generate the archived reference.
    keep = np.isin(base["day"], split["val"][20:])
    assert keep.sum() == 100
    for arm in ("up", "both"):
        obs = env.reset(episodes)
        guard = park.brake(pred)
        output = {k: [] for k in ("air", "nh4", "max_do", "before", "after", "prev")}
        same = np.ones(len(episodes), dtype=bool)
        for t in range(steps):
            actor = policy.agent.act_det(obs)[:, 0]
            previous = env.prev_air.copy()
            chosen, orig = proposal(actor, previous, limits.up, limits.down if arm == "both" else None)
            proposed = park.action_to_air(chosen)
            np.testing.assert_array_equal(orig[same], base["proposed_air"][same, t])
            action, _ = guard(obs, chosen, env)
            obs, _, _, _, info = env.step(action)
            air = info["air"]
            same &= air == base["air"][:, t]
            nh, do = env.state[:, 0], env.state[:, 2:].max(axis=1)
            np.testing.assert_array_equal(nh[same], base["nh4"][same, t])
            np.testing.assert_array_equal(do[same], base["max_do"][same, t])
            np.testing.assert_array_less(proposed - previous, limits.up + 1e-8)
            if arm == "both":
                np.testing.assert_array_less(previous - proposed, limits.down + 1e-8)
            for key, val in zip(output, (air, nh, do, orig, proposed, previous)):
                output[key].append(val[keep].copy())
        if not probe:
            folder = out / period / world
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"s{seed}_{arm}.npz"
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f, day=base["day"][keep], member=base["member"][keep],
                                    **{k:np.stack(v, axis=1) for k,v in output.items()})
            tmp.replace(path)
        print(period, seed, world, arm, steps, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("period", choices=("early", "late"))
    parser.add_argument("seed", type=int, choices=range(10, 15))
    parser.add_argument("world", choices=("raw", "refit"))
    parser.add_argument("--probe", action="store_true")
    a = parser.parse_args()
    run(a.out, a.period, a.seed, a.world, a.probe)
