"""Replay fixed ammonia thresholds through the same residual interface as e234."""
from pathlib import Path
import sys

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e234"))
from representation_trial import base

OUT = base.ROOT / "e236"
RULES = {"low03x08": (.3, .8), "low03x09": (.3, .9), "low05x08": (.5, .8),
         "low05x09": (.5, .9), "high05x09": (.5, .9), "neutral": (0., 1.)}


def replay(world, name):
    OUT.mkdir(exist_ok=True)
    train, days, env, floor = base.world(world)
    model = joblib.load(base.ROOT / "e225/feedback.joblib")
    threshold, scale = RULES[name]
    eps = [(d, 4) for d in days]
    env.reset(eps * 9)
    noise = np.stack([np.zeros((len(days), 7))] + [np.random.default_rng(23100+i).normal(
        0., .001, (len(days), 7)) for i in range(8)]).reshape(-1, 7)
    trace, starts, scales = [], [], []
    for t in range(95):
        if t < 84 and t % 12 == 0:
            nh = env.state[:, 0].copy()
            trigger = nh > threshold if name.startswith("high") else nh <= threshold
            multiplier = np.clip(np.where(trigger, scale, 1.) + noise[:, t//12], .7, 1.3)
            starts.append(nh)
            scales.append(multiplier)
        flow = base.f.command(model, env.state, env.x["exo"][:, t], multiplier if t < 84 else 1., floor)
        _, _, _, done, info = env.step(base.f.park.air_to_action(flow))
        trace.append(np.column_stack([info["air"], env.state[:, 0], env.state[:, 2:].max(1)]))
    assert done
    h = np.stack(trace, axis=1).reshape(9, len(days), 95, 3)
    with np.load(base.ROOT / "e229/eval" / world / "controls.npz") as z:
        idx = z["member"] == 4
        np.testing.assert_array_equal(z["day"][idx], days)
        if name == "neutral":
            np.testing.assert_allclose(h[0], z["neutral"][idx], atol=1e-8, rtol=0)
    assert np.isfinite(h).all()
    air = np.concatenate([env.day_data[d]["air"][:95] for d in train])
    dest = OUT / f"{world}_{name}.npz"
    tmp = dest.with_suffix(".part.npz")
    np.savez_compressed(tmp, trace=h, day=days, starts=np.stack(starts,1).reshape(9,-1,7),
                        scale=np.stack(scales,1).reshape(9,-1,7), quantiles=np.quantile(air,[.01,.05]))
    tmp.replace(dest)
    print(world, name, h.shape, flush=True)


if __name__ == "__main__":
    replay(*sys.argv[1:])
