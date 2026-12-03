"""Evaluate the frozen concentration and representation rules on recorded allocation."""
import argparse
import os
from pathlib import Path
import sys

import joblib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1132"))
import replay

ROOT, REF = replay.ROOT, replay.REF
RAW = Path(os.getenv("E1139_OUT", ROOT / "e1139"))
PERIODS = ("train", "held", "dev_raw")
RULES = replay.prev.RULES
ARMS = np.array([rule[0] for rule in RULES] + ["U"] * len(replay.DEPTH))
SETTINGS = np.array([rule[1] for rule in RULES] + list(replay.DEPTH))


def run(fit):
    torch.set_num_threads(1)
    _, _, env, floor = REF.T.base.world("raw")
    env.dyn, digest = replay.dynamics(env, fit)
    controller = joblib.load(ROOT / "e225/feedback.joblib")
    bank = REF.bank()
    with np.load(REF.OUT / "calibration.npz") as z:
        reference = dict(z)
    with np.load(replay.prev.old.OUT / "cutoffs.npz") as z:
        cuts = dict(z)
    RAW.mkdir(parents=True, exist_ok=True)
    with np.load(ROOT / f"e1132/fit_{fit}.npz") as previous:
        dates = [previous[p + "_days"] for p in PERIODS]
        assert list(map(len, dates)) == [81, 27, 27]
        ordered = np.concatenate(dates)
        assert np.all(ordered[1:] > ordered[:-1])
        np.testing.assert_array_equal(dates[0], reference["day"])
        assert previous["digest"] == digest
        for period, days in zip(PERIODS, dates):
            if period == "dev_raw":
                with np.load(ROOT / f"e1131/dev_{fit}.npz") as z:
                    np.testing.assert_array_equal(z["day"], days)
                    np.testing.assert_array_equal(z["arm"], ARMS[:len(RULES)])
                    np.testing.assert_array_equal(z["q"], SETTINGS[:len(RULES)])
                    trace, actions = z["trace"], z["actions"]
                uniform = previous["u"]
            else:
                episodes = [(d, m) for d in days for m in range(5)]
                obs = env.reset(episodes * len(RULES))
                trace, actions = replay.prev.old.replay_rules(
                    env, floor, controller, obs, RULES, bank, reference, cuts, {}, len(episodes))
                uniform = replay.uniform(env, controller, floor, days)
            base_and_n25 = [0, RULES.index(("N", 25, True))]
            np.testing.assert_array_equal(trace[base_and_n25], previous[period + "_trace"])
            assert np.isfinite(uniform).all() and not actions[:, :, 0].any()
            path = RAW / f"{period}_{fit}.npz"
            temp = path.with_suffix(".part.npz")
            np.savez_compressed(temp, day=days, arm=ARMS, setting=SETTINGS, digest=digest,
                                trace=np.concatenate((trace, uniform)), actions=actions[:, :, 1:])
            temp.replace(path)
            print(fit, period, len(days), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fit", type=int, choices=replay.prev.SEEDS)
    run(parser.parse_args().fit)
