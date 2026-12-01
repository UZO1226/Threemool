"""Run the locked threshold feedback and its controls on the prefix-108 training days."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e211"))
from replay import choices, command


def run(root, world, seed):
    torch.set_num_threads(1)
    choices.base.DeviceConfig().select_device(-1)
    fold, prepared = choices.folds.paths(root / "e139/main", 108)
    splits, days = choices.folds.load_days(prepared / "data.pkl")
    train = splits["train"]
    assert len(set(train)) == 108 and max(train) < min(splits["val"])
    episodes = choices.old.all_episodes(train, 5)
    path = prepared if world == "raw" else root / "e198/prefix108"
    dyn = choices.trial.fast.FastDynamics(path / "surrogate.pkl")
    env = choices.trial.fast.BatchEnv({d: days[d] for d in train}, dyn)
    dest = root / "e214" / world
    dest.mkdir(parents=True, exist_ok=True)
    if seed is None:
        env.reset(episodes)
        hits = np.zeros(len(episodes), dtype=int)
        for _ in range(95):
            env.step(env.historical_action())
            hits += np.abs(env.state[:, 0] - dyn.hi[0]) <= 1e-8
        np.savez_compressed(dest / "recorded.npz", day=[d for d, _ in episodes], member=env.member, hits=hits)
        return
    policy = choices.trial.factory("fcsrl", seed, prepared, choices.base.common.config(66))
    policy.load(fold / f"fcsrl/seed_{seed}/model_final")
    cell = dest / f"s{seed}"
    cell.mkdir(exist_ok=True)
    for arm in ("actor", "two_sided", "up_only"):
        target = cell / (arm + ".npz")
        if target.exists():
            continue
        obs = env.reset(episodes)
        trace = {key: [] for key in ("before", "proposal", "air", "nh4", "max_do")}
        for _ in range(95):
            before = obs[:, 0].copy()
            actor = policy.act_det(obs)[:, 0]
            action = actor if arm == "actor" else command(actor, before, 4., .25, arm == "two_sided")
            obs, _, _, done, info = env.step(action)
            for k, v in zip(trace, (before, choices.old.action_to_air(actor), info["air"],
                                    env.state[:, 0], env.state[:, 2:].max(1))):
                trace[k].append(v.copy())
        assert done
        tmp = target.with_suffix(".part.npz")
        np.savez_compressed(tmp, **{k: np.stack(v, axis=1) for k, v in trace.items()},
                            day=[d for d, _ in episodes], member=env.member)
        tmp.replace(target)
    print(world, seed, "three arms complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("world", choices=("raw", "refit"))
    parser.add_argument("seed", type=int, nargs="?", choices=range(10, 15))
    args = parser.parse_args()
    run(args.root, args.world, args.seed)
