"""Fit only on historical branch outcomes before physically running each selector."""
import argparse
import fcntl
from pathlib import Path

import numpy as np

from cost_policy import (HistoricalStudy, MODES, PROJECT, STAGES, WORLDS, learn, park,
                         predict, publish, responses, rollout, select)


def probe():
    values = np.zeros((2, 3, 3, 4))
    values[:, :, 0, 0] = 2.
    values[:, :, 1, 0] = 1.
    values[0, 0, 0, 1], values[1, 0, 0, 1] = 15., -15.
    values[:, 1, :, 3] = .0500001
    values[:, 2, :, 0] = 0.
    np.testing.assert_array_equal(select(values, True), [2, 0, 0])
    np.testing.assert_array_equal(select(values, False), [1, 0, 0])
    np.testing.assert_array_equal(select(values[::-1], True), [2, 0, 0])
    cost = np.zeros((2, 4, 4))
    cost[:, 2] = [-12, 15, -30, 4.75]
    np.testing.assert_allclose(responses(cost, np.array([1200., 0.]))[:, 1],
                               [[1., 15., -30., .05], [0., 15., -30., .05]])


def run(root, seed, testing):
    study = HistoricalStudy(seed, root / PROJECT)
    with (study.out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        model = learn(root, study)
        if testing:
            probe()
            model["separate"] = np.zeros_like(model["separate"])
            episodes = park.choices.old.all_episodes(study.dates["fit"], 5)
            traced = rollout(study, "raw", episodes, "agreement", model)
            assert (traced["profile"] == 0).all()
            with np.load(root / "e281_flow_memory" / f"s{seed}/fit/raw/baseline.npz") as base:
                for k in ("day", "member", "nh4", "air", "max_do"):
                    np.testing.assert_array_equal(traced[k], base[k])
            print("Paired training rows, regression solvers, both admission rules and neutral physical replay verified", flush=True)
            return
        for stage in STAGES:
            episodes = park.choices.old.all_episodes(study.dates[stage], 5)
            for world in WORLDS:
                dest = study.out / stage / world
                dest.mkdir(parents=True, exist_ok=True)
                for mode in MODES:
                    path = dest / f"{mode}.npz"
                    if not path.is_file():
                        trace = rollout(study, world, episodes, mode, model)
                        publish(path, **trace)
                    print(seed, stage, world, mode, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seed", type=int, choices=range(10, 15))
    p.add_argument("--probe", action="store_true")
    args = p.parse_args()
    run(args.root, args.seed, args.probe)
