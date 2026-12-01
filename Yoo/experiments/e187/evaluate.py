"""Replay frozen e174 controllers at prespecified physical airflow multipliers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e174"))
import closed_loop as native

OUT = native.root / "e187/main"
ARMS = ("full", "frozen")
SCALES = (800, 900, 1000, 1100, 1200)
POLICIES = {}


def path(arm, seed, world, mode, scale):
    if scale == 1000:
        return native.OUT / arm / f"seed_{seed}" / f"{world}_{mode}.npz"
    return OUT / arm / f"seed_{seed}" / f"{world}_{mode}_{scale}.npz"


def evaluate(job):
    arm, seed, world, mode, scale = job
    start = time.monotonic()
    dest = path(*job)
    if scale != 1000 and dest.exists():
        return
    if (arm, seed) not in POLICIES:
        agent = native.factory(arm, seed, native.prep, native.base.common.config(66))
        agent.load(native.OUT / arm / f"seed_{seed}/model_final")
        POLICIES[arm, seed] = agent
    def action(obs):
        raw = POLICIES[arm, seed].act_det(obs)[:, 0]
        return native.previous.old.scale_action(raw, scale)
    guard = native.brake(native.G["brake_dyn"])
    def shield(obs, command, env):
        return guard(obs[:, :11], command, env)
    _, logs = native.previous.old.rollout_log(native.G["env"][world], native.G["dates"], action,
                                              shield=shield if mode == "on" else None)
    assert logs["air"].shape == (200, 95)
    if scale == 1000:
        with np.load(dest) as ref:
            for k, value in logs.items():
                np.testing.assert_array_equal(value, ref[k])
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".partial.npz")
        np.savez_compressed(tmp, **logs)
        tmp.replace(dest)
    print("PASS", *job, round(time.monotonic()-start, 1), flush=True)


def setup_worker():
    native.setup()
    assert native.G["dates"][0] == "2021-10-01"


def main(workers):
    with ProcessPoolExecutor(workers, initializer=setup_worker, mp_context=get_context("spawn")) as pool:
        checks = product(ARMS, [0], native.WORLDS, native.FILTERS, [1000])
        list(pool.map(evaluate, checks))
        jobs = [(a, s, w, m, k) for s, k, w, m, a in product(
                range(8), [800, 1200, 900, 1100], native.WORLDS, native.FILTERS, ARMS)]
        list(pool.map(evaluate, jobs))
    print("All 8 base replays and 256 new rollouts complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=7)
    main(parser.parse_args().jobs)
