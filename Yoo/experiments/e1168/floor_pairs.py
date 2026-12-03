"""Score a neutral state before the decision and join its paired single-cut branch."""
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1166"))
from curves import ROOT, REF, worlds

OUT = Path(os.getenv("E1168_OUT", ROOT / "e1168"))
FITS = range(113101, 113109)


def extract(fit):
    torch.set_num_threads(1)
    _, _, env, floor = REF.T.base.world("raw")
    env.dyn, digest = worlds.replay.dynamics(env, fit)
    controller = joblib.load(ROOT / "e225/feedback.joblib")
    with np.load(ROOT / f"e1156/run_3_{fit}.npz") as saved:
        days = saved["day"]
        assert len(days) == 27 and digest == saved["digest"]
        library = saved["library"]
        levels = saved["state"][:, 0]
    episodes = [(day, member) for day in days for member in range(5)]
    obs = env.reset(episodes)
    history = [obs[:, 0].copy()] * 4
    states, path = [], []
    for t in range(95):
        if t in range(12, 73, 12):
            states.append(np.column_stack([obs, obs[:,0]-history[-1], obs[:,0]-history[0]]))
        history = [*history[1:], obs[:,0].copy()]
        obs, metrics = REF.T.p.advance(env, controller, 1., floor)
        path.append(metrics)
    states = np.stack(states)
    trace = np.stack(path, axis=1)
    with np.load(ROOT / f"e1132/fit_{fit}.npz") as reference:
        np.testing.assert_array_equal(reference["held_days"], days)
        np.testing.assert_array_equal(trace, reference["held_trace"][0])
    np.testing.assert_array_equal(REF.metrics(trace), library[0])
    np.testing.assert_array_equal(states[:,:,0], levels)
    bank = REF.bank()
    scores = []
    with np.load(ROOT / "e1167/cal_recorded.npz") as cal:
        assert len(cal["day"]) == 81 and max(cal["day"]) < min(days)
        for kind in ("feasibility", "head"):
            signals = REF.signals(bank[kind], states).reshape(6,len(episodes),32)
            ranks = [[REF.percentile(cal[kind][j,k], signals[j,:,k]) for k in range(32)] for j in range(6)]
            scores.append(np.mean(ranks,axis=1))
    scores.append(states[:,:,-1])
    effect = library[1 << np.arange(6)] - library[0]
    assert np.isfinite(scores).all() and np.isfinite(effect).all()
    OUT.mkdir(exist_ok=True, parents=True)
    tmp = OUT / f"fit_{fit}.part.npz"
    np.savez_compressed(tmp, day=days, digest=digest, state=states, score=np.stack(scores,axis=-1), effect=effect)
    tmp.replace(OUT / f"fit_{fit}.npz")
    print(fit, "neutral replay and decision levels exact", flush=True)


if __name__ == "__main__":
    extract(int(sys.argv[1]))
