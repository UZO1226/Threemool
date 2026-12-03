"""Recalibrate the NH4-only feedback curves using each fold's 54 days."""
import argparse
import os
from pathlib import Path
import sys

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1143"))
from schedules import BITS, REF, ROOT, replay

RAW = Path(os.environ.get("E1144_OUT", ROOT/"e1144"))
TABLES = Path(os.environ.get("E1144_TABLES", HERE))
OLD = replay.prev.old
RULES = [("B", 0, False)] + [("N", q, True) for q in OLD.QUANTILES]


def run(fit, smoke):
    _, _, env, floor = REF.T.base.world("raw")
    env.dyn, digest = replay.dynamics(env, fit)
    controller = joblib.load(ROOT/"e225/feedback.joblib")
    with np.load(ROOT/"e1112/train.npz") as z:
        days = z["day"]
        assert len(days) == 81 and np.all(days[1:] > days[:-1])
        x = z["state"][:, 1:, 0].reshape(81, 4, 6)
    with np.load(ROOT/f"e1143/fit_{fit}.npz") as z:
        np.testing.assert_array_equal(z["day"], days)
        assert z["digest"].item() == digest
        library = z["metrics"]
    with np.load(ROOT/f"e1139/train_{fit}.npz") as z:
        trace = z["trace"][0]
        features = np.column_stack((trace[:,11,1], trace[:,11,1]-trace[:,7,1], trace[:,11,2]))
    panels = []
    commands = []
    for held in np.array_split(np.arange(81), 3):
        train = np.setdiff1d(np.arange(81), held)
        values = x[train].reshape(-1,6)
        ref = {"nh4":np.sort(values.T)}
        ranks = np.stack([REF.percentile(ref["nh4"][j], values[:,j]) for j in range(6)])
        cuts = {"nh4":np.quantile(ranks, np.array(OLD.QUANTILES)/100, axis=1)}
        dates = days[:1] if smoke else days
        episodes = [(d,m) for d in dates for m in range(5)]
        obs = env.reset(episodes*len(RULES))
        paths, acts = OLD.replay_rules(env, floor, controller, obs, RULES, {}, ref, cuts, {},len(episodes))
        codes = acts[:,:,1:] @ BITS
        metrics = REF.metrics(paths)
        np.testing.assert_allclose(metrics,library[codes,np.arange(len(episodes))],rtol=0,atol=1e-9)
        np.testing.assert_array_equal(paths[0],trace[:len(episodes)])
        panels.append(metrics.reshape(6,len(dates),5,4))
        commands.append(codes)
        if smoke:
            break
    if not smoke:
        RAW.mkdir(exist_ok=True, parents=True)
        path=RAW/f"controls_{fit}.npz"
        tmp=path.with_suffix(".part.npz")
        np.savez_compressed(tmp, curves=panels, codes=commands, features=features.reshape(81,5,3), day=days)
        tmp.replace(path)
    print(fit,len(dates),len(panels),"reference curves and neutral prefix checked",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("fit",type=int,choices=replay.prev.SEEDS)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    run(args.fit,args.smoke)
