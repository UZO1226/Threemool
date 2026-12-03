"""Replay frozen F/H/N policies under new fits of the same DARROW dynamics."""
import argparse
import hashlib
import os
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e1121"))
import allocation as old

REF = old.base
ROOT = REF.ROOT
PREP = ROOT/"e139/main/prefix108/prepared"
OUT = Path(os.environ.get("E1131_OUT", ROOT/"e1131"))
SEEDS = tuple(range(113101,113109))
RULES = [("B",0,False)] + [(a,q,True) for a in ("F","H","N") for q in old.QUANTILES]


def model_path(seed):
    if seed == 0:
        return PREP/"surrogate.pkl"
    source = pd.read_pickle(PREP/"data.pkl")
    days = source["days"]["train"]
    with np.load(ROOT/"e1107/dev_raw.npz") as z:
        assert len(days) == len(set(days)) == 108 and not set(days)&set(z["day"])
    folder = OUT/f"model_{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/"surrogate.pkl"
    if not path.exists():
        frame = pd.concat([source["data"].loc[day] for day in days])
        assert len(frame)==108*96
        trainer = REF.T.base.f.park.choices.folds.train_gbm
        temp = folder/"surrogate.part.pkl"
        trainer(frame, dict(train=days,val=days[-22:]), temp, seed=seed)
        temp.replace(path)
    return path


def run(seed):
    path = model_path(seed)
    _,_,env,floor = REF.T.base.world("raw")
    env.dyn = type(env.dyn)(path)
    REF.evaluation.reuse_identical_predictions(env)
    fb = joblib.load(ROOT/"e225/feedback.joblib")
    with np.load(REF.SOURCE/"dev_raw.npz") as z:
        days = z["day"]
    with np.load(REF.OUT/"calibration.npz") as z:
        ref = dict(z)
    with np.load(old.OUT/"cutoffs.npz") as z:
        cutoffs = dict(z)
    assert len(days)==27 and not set(days)&set(ref['day'])
    episodes = [(d,m) for d in days for m in range(5)]
    obs = env.reset(episodes*len(RULES))
    trace,actions = old.replay_rules(env,floor,fb,obs,RULES,REF.bank(),ref,cutoffs,{},len(episodes))
    metrics = REF.metrics(trace)
    if seed == 0:
        with np.load(old.OUT/"dev_raw_0.npz") as z:
            indices = [np.flatnonzero((z["arm"]==a)&(z["q"]==q)&(z["last"]==last)).item() for a,q,last in RULES]
            for key, value in [("trace",trace),("metrics",metrics),("actions",actions)]:
                np.testing.assert_array_equal(z[key][indices], value)
        print("Original fit reproduced exactly", flush=True)
        return
    OUT.mkdir(exist_ok=True,parents=True)
    tmp = OUT/f"dev_{seed}.part.npz"
    arms,qs,_ = zip(*RULES)
    np.savez_compressed(tmp,day=days,seed=seed,arm=arms,q=qs,trace=trace,actions=actions,
                        metrics=metrics,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    tmp.replace(OUT/f"dev_{seed}.npz")
    print(seed,len(episodes)*len(RULES),"daily paths",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=(0,*SEEDS))
    run(parser.parse_args().seed)
