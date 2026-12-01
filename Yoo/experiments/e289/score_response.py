"""Reconstruct recorded decisions independently before scoring daily physical trajectories."""
import argparse
from pathlib import Path

import numpy as np

from cost_policy import LABEL_PROJECT, MODES, PROJECT, STAGES, WORLDS
from profile_results import report


def reconstruct(obs, model, mode):
    x = obs.reshape(-1, obs.shape[-1]).astype(float)
    if mode == "classification":
        z = (x - model["class_mu"]) / model["class_sd"]
        parameters = model["class_matrix"]
        ids = (z @ parameters[:-1] + parameters[-1]).argmax(axis=1)
    else:
        z = np.column_stack([(x - model["mu"]) / model["sd"], np.ones(len(x))])
        matrices = [model["pooled"]] if mode == "pooled" else model["separate"]
        values = np.stack([(z @ matrix).reshape(len(x), 3, 4) for matrix in matrices])
        if mode != "agreement":
            values = values.mean(axis=0, keepdims=True)
        ids = np.zeros(len(x), dtype=int)
        best = np.zeros(len(x))
        for profile in range(3):
            q = values[:, :, profile]
            allowed = ((q[:, :, 0] > 0) & (q[:, :, 1] <= 0) &
                       (q[:, :, 2] <= 0) & (q[:, :, 3] <= .05)).all(axis=0)
            score = q[:, :, 0].min(axis=0)
            better = allowed & (score > best)
            ids[better] = profile + 1
            best[better] = score[better]
    return ids.reshape(obs.shape[:-1])


def score(root, seeds, stages, worlds):
    for seed in seeds:
        base = root / PROJECT / f"s{seed}"
        with np.load(base / "model.npz") as f:
            model = dict(f)
        for stage in stages:
            for world in worlds:
                for mode in MODES:
                    with np.load(base / stage / world / f"{mode}.npz") as trace:
                        actual = reconstruct(trace["decision_obs"], model, mode)
                        np.testing.assert_array_equal(actual, trace["profile"])
    sources = dict.fromkeys(MODES, PROJECT)
    sources["visited_day"] = LABEL_PROJECT
    report(root, seeds, stages, worlds, PROJECT, sources)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    p.add_argument("--stage", choices=STAGES)
    p.add_argument("--world", choices=WORLDS)
    args = p.parse_args()
    score(args.root, [args.seed] if args.seed is not None else range(10, 15),
          [args.stage] if args.stage else STAGES, [args.world] if args.world else WORLDS)
