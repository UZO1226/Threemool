"""Use only decision-time measurements and a deterministic clock for planning."""
from copy import copy
from pathlib import Path
import sys
from unittest.mock import patch

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e247"))
import planner

OUT = planner.base.ROOT / "e248"
original_forecast = planner.forecast


def held_inputs(env):
    current = env.x["exo"][:, env.t]
    steps = env.x["exo"].shape[1]
    minute = np.rint(np.arctan2(current[:, 2], current[:, 3]) * 1440 / (2*np.pi)).astype(int)
    minutes = (minute[:, None] + 15*(np.arange(steps)-env.t)) % 1440
    hours = minutes//60 + (minutes%60)/60
    exo = np.broadcast_to(current[:, None], (len(current), steps, current.shape[1])).copy()
    exo[:, :, 2] = np.sin(2*np.pi*hours/24)
    exo[:, :, 3] = np.cos(2*np.pi*hours/24)
    frac = np.broadcast_to(env.x["frac"][:, env.t:env.t+1], env.x["frac"].shape)
    return {"exo": exo, "frac": frac}


def forecast(env, model, floor, stage):
    proxy = copy(env)
    proxy.x = held_inputs(env)
    return original_forecast(proxy, model, floor, stage)


def smoke():
    _, dates, env, floor = planner.base.world("raw")
    env.reset([(d, m) for d in dates[:2] for m in range(5)])
    model = joblib.load(planner.base.ROOT/"e225/feedback.joblib")
    for t in (0, 12, 72):
        env.t = t
        inputs = held_inputs(env)
        np.testing.assert_allclose(inputs["exo"][:, :, 2:4], env.x["exo"][:, :, 2:4], atol=1e-14, rtol=0)
        scores = forecast(env, model, floor, t//12)
        altered = copy(env)
        altered.x = {k: v.copy() for k,v in env.x.items()}
        for key in ("exo", "frac"):
            altered.x[key][:, t+1:] = np.nan
        np.testing.assert_array_equal(forecast(altered, model, floor, t//12), scores)
    print("clock progression and invariance to future records verified")


if __name__ == "__main__":
    if sys.argv[1] == "smoke":
        smoke()
    else:
        with patch.object(planner, "forecast", forecast), patch.object(planner, "OUT", OUT):
            planner.run(sys.argv[1], "dev", int(sys.argv[2]))
