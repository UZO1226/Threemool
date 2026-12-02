"""Replay fixed aeration policies over whole-day, fixed-member trajectories."""
from pathlib import Path
import sys
from unittest.mock import patch

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e239"))
import compensation as cp

base = cp.base
ROOT = base.ROOT / "e240"
RULES = {"neutral": -np.inf, "rule03": .3, "rule05": .5, "rule10": 1., "rule20": 2.}
DRAWS = (-1, 23901, 23902)


def evaluate(arm, seed):
    model = joblib.load(base.ROOT / "e225/feedback.joblib")
    agent = None
    if arm not in RULES:
        assert arm in ("full", "frozen") and seed in range(8, 16)
        agent = base.make_agent(arm, seed)
        agent.load(base.ROOT / "e234" / arm / f"seed{seed}/last")
    for world in ("raw", "refit"):
        train, dev, env, floor = base.world(world)
        for split, days in (("train", train), ("dev", dev)):
            eps = [(day, member) for day in days for member in range(5)]
            values = []
            for draw in DRAWS:
                daily = np.zeros((len(days), 7))
                if draw != -1 and arm != "neutral":
                    daily = np.random.default_rng(draw).normal(0., .001, daily.shape)
                noise = np.repeat(daily, 5, axis=0)
                env.reset(eps)
                if agent is None:
                    h = cp.rule_roll(env, model, floor, RULES[arm], noise, cp.capped)
                else:
                    with patch.object(base.f, "command", cp.it.limited):
                        _, h, _ = base.roll(agent, env, model, floor, False, multiplier_noise=noise)
                np.testing.assert_array_equal(env.member, [m for _, m in eps])
                assert h.shape == (len(eps), 95, 3) and np.isfinite(h).all()
                values.append(base.metrics(h).reshape(len(days), 5, 4))
            dest = ROOT / world / split / f"{arm}_{seed}.npz"
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_suffix(".part.npz")
            np.savez_compressed(temp, metrics=values, day=days, member=np.arange(5), draw=DRAWS)
            temp.replace(dest)
        print(world, arm, seed, flush=True)


if __name__ == "__main__":
    evaluate(sys.argv[1], int(sys.argv[2]))
