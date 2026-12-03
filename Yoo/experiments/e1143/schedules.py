"""Enumerate the six binary decisions of the fixed DARROW controller."""
import argparse
import os
from pathlib import Path
import sys

import joblib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1139"))
from periods import REF, ROOT, replay

RAW = Path(os.getenv("E1143_OUT", ROOT / "e1143"))
BITS = 1 << np.arange(6)
SCHEDULES = (np.arange(64)[:, None] & BITS) != 0


def run(fit, smoke):
    torch.set_num_threads(1)
    _, _, env, floor = REF.T.base.world("raw")
    env.dyn, digest = replay.dynamics(env, fit)
    controller = joblib.load(ROOT / "e225/feedback.joblib")
    with np.load(ROOT / f"e1139/train_{fit}.npz") as saved:
        assert saved["digest"].item() == digest
        days = saved["day"]
        old = saved["trace"]
        actions = saved["actions"] @ BITS
        all_cut = np.flatnonzero((saved["arm"] == "U") & (saved["setting"] == 10)).item()
    assert len(days) == 81
    if smoke:
        days = days[:1]
    pieces = []
    for first in range(0, len(days), 9):
        subset = days[first:first+9]
        episodes = [(d, m) for d in subset for m in range(5)]
        n = len(episodes)
        env.reset(episodes * len(SCHEDULES))
        trace = np.empty((64, n, 95, 3))
        for step in range(95):
            stage = step//12 - 1
            scale = np.repeat(np.where(SCHEDULES[:, stage], .9, 1.), n) if 0 <= stage < 6 else 1.
            _, values = REF.T.p.advance(env, controller, scale, floor)
            trace[:, :, step] = values.reshape(64, n, 3)
        ids = np.arange(first*5, first*5+n)
        np.testing.assert_array_equal(trace[[0, 63]], old[[0, all_cut]][:, ids])
        for rule, codes in enumerate(actions):
            np.testing.assert_array_equal(trace[codes[ids], np.arange(n)], old[rule, ids])
        pieces.append(REF.metrics(trace))
    if not smoke:
        RAW.mkdir(exist_ok=True, parents=True)
        path = RAW / f"fit_{fit}.npz"
        tmp = path.with_suffix(".part.npz")
        np.savez_compressed(tmp, day=days, schedules=SCHEDULES, metrics=np.concatenate(pieces,axis=1),
                            fit=fit, digest=digest)
        tmp.replace(path)
    print(fit, len(days), "days; neutral, full cut and all F/H/N paths exact", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fit", type=int, choices=replay.prev.SEEDS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.fit, args.smoke)
