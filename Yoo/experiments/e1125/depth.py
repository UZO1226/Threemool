"""Run the locked depth schedules on their own simulated state."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1121"))
import allocation as prior

base = prior.base
OUT = Path(os.environ.get("E1125_OUT", base.ROOT / "e1125"))
RULES = [("B", 0, True)] + [
    (arm, depth, last)
    for last in (False, True)
    for arm, depths in (("U", (1, 2, 3, 4, 5, 7, 10)), ("T", (3, 5, 10)))
    for depth in depths
]


def run(fit, smoke):
    with np.load(base.OUT / "calibration.npz") as file:
        ref = dict(file)
    cutoffs = ref["cutoffs"][base.RULES.index(("nh4", .5))]
    for period in base.CONDITIONS:
        with np.load(prior.OUT / f"{period}_{fit}.npz") as old:
            days = old["day"][:2] if smoke else old["day"]
            n = len(days) * 5
            assert not set(days) & set(ref["day"])
            env, floor, digest, controller, obs = prior.start(fit, days, range(5), len(RULES))
            assert digest == old["digest"].item()
            trace = np.empty((len(RULES), n, 95, 3))
            action = np.zeros((len(RULES), n, 7), dtype=bool)
            scale = np.ones((len(RULES), n))
            for t in range(95):
                stage = t // 12
                if t % 12 == 0:
                    scale.fill(1.)
                    if 1 <= stage <= 6:
                        state = obs.reshape(len(RULES), n, -1)
                        for i, (arm, depth, last) in enumerate(RULES):
                            if arm == "B" or (stage == 6 and not last):
                                continue
                            use = (np.ones(n, dtype=bool) if arm == "U" else
                                   base.percentile(ref["nh4"][stage-1], state[i, :, 0]) <= cutoffs[stage-1])
                            action[i, :, stage] = use
                            scale[i, use] = 1. - depth / 100
                obs, values = base.T.p.advance(env, controller, scale.ravel(), floor)
                trace[:, :, t] = values.reshape(len(RULES), n, 3)
            old_trace, old_action = old["trace"], old["actions"]
            np.testing.assert_array_equal(trace[0], old_trace[0, :n])
            for last in (False, True):
                new_i = RULES.index(("T", 10, last))
                old_i, = np.flatnonzero((old["arm"] == "N") & (old["q"] == 50) & (old["last"] == last))
                np.testing.assert_array_equal(trace[new_i], old_trace[old_i, :n])
                np.testing.assert_array_equal(action[new_i], old_action[old_i, :n])
            assert np.isfinite(trace).all()
            if not smoke:
                OUT.mkdir(parents=True, exist_ok=True)
                tmp = OUT / f"{period}_{fit}.part.npz"
                np.savez_compressed(tmp, day=days, fit=fit, digest=digest, trace=trace, actions=action,
                                    arm=[r[0] for r in RULES], depth=[r[1] for r in RULES],
                                    last=[r[2] for r in RULES])
                tmp.replace(OUT / f"{period}_{fit}.npz")
        print(period, fit, n, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fit", type=int, choices=prior.FITS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.fit, args.smoke)
