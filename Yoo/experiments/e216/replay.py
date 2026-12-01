"""Compare NH4 feedback with and without a current-DO veto."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e211"))
from replay import choices, command


def feedback(action, nh, max_do, family):
    adjusted = command(action, nh, 4., .25, True)
    if family == "rule":
        return adjusted
    return np.where((nh >= 4.) & (max_do >= 1.8), action, adjusted)


def run(root, split, world, seed):
    dest = root / "e216"
    scales = (925, 950, 975)
    if split == "val":
        chosen = json.loads((dest / "selection.json").read_text())["selected"]
        if chosen is None:
            raise ValueError("No eligible training multiplier")
        assert chosen in scales
        scales = (chosen,)
    arms = [(family, s) for s in scales for family in ("rule", "gate")]
    torch.set_num_threads(1)
    choices.base.DeviceConfig().select_device(-1)
    fold, prep = choices.folds.paths(root / "e139/main", 108)
    splits, days = choices.folds.load_days(prep / "data.pkl")
    dates = splits[split]
    assert len(set(dates)) == (108 if split == "train" else 40)
    episodes = choices.old.all_episodes(dates, 5)
    dynamics_path = prep if world == "raw" else root / "e198/prefix108"
    dyn = choices.trial.fast.FastDynamics(dynamics_path / "surrogate.pkl")
    env = choices.trial.fast.BatchEnv({d: days[d] for d in dates}, dyn)
    agent = choices.trial.factory("fcsrl", seed, prep, choices.base.common.config(66))
    agent.load(fold / f"fcsrl/seed_{seed}/model_final")
    anchor = (root / f"e214/{world}/s{seed}/actor.npz" if split == "train" else
              root / f"e199/{world}/p108_s{seed}/actor_1000.npz")
    with np.load(anchor) as z:
        original = z["air"][:, 0]
    cell = dest / split / world / f"s{seed}"
    cell.mkdir(exist_ok=True, parents=True)
    for family, scale in arms:
        target = cell / f"{family}_{scale}.npz"
        if target.exists():
            continue
        obs = env.reset(episodes)
        trace = {k: [] for k in ("before", "before_do", "proposal", "air", "nh4", "max_do")}
        for step in range(95):
            before = obs[:, 0].copy()
            actor = agent.act_det(obs)[:, 0]
            proposal = choices.old.action_to_air(actor)
            if not step:
                np.testing.assert_allclose(original, proposal, atol=1e-7, rtol=0)
            action = choices.old.scale(actor, scale)
            before_do = obs[:, 2:5].max(axis=1)
            action = feedback(action, before, before_do, family)
            obs, _, _, done, info = env.step(action)
            for key, value in zip(trace, (before, before_do, proposal, info["air"], env.state[:, 0],
                                          env.state[:, 2:].max(1))):
                trace[key].append(value.copy())
        assert done
        tmp = target.with_suffix(".part.npz")
        np.savez_compressed(tmp, **{k: np.stack(v, axis=1) for k, v in trace.items()},
                            day=[d for d, _ in episodes], member=env.member)
        tmp.replace(target)
    print(split, world, seed, len(arms), "arms complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=("train", "val"))
    p.add_argument("world", choices=("raw", "refit"))
    p.add_argument("seed", type=int, choices=range(10, 15))
    a = p.parse_args()
    run(a.root, a.split, a.world, a.seed)
