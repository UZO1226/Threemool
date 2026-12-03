"""Evaluate frozen air-saving rules under three zonal allocation schedules."""
import argparse
from copy import copy
import os
from pathlib import Path
import sys

import joblib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1132"))
import replay

REF = replay.REF
ROOT = replay.ROOT
OUT = Path(os.getenv("E1137_OUT", ROOT / "e1137"))
WORLDS = ("recorded", "daily", "clock")
RULES = replay.prev.RULES


def environment(source, mode, days, clock_profile):
    env = copy(source)
    env.day_data = source.day_data.copy()
    for day in days:
        row = source.day_data[day]
        frac = row["frac"]
        if mode == "daily":
            frac = np.broadcast_to(frac.mean(axis=0), frac.shape)
        elif mode == "clock":
            frac = clock_profile
        np.testing.assert_allclose(frac.sum(axis=1), 1., atol=1e-12)
        assert np.all(frac>=0)
        env.day_data[day] = dict(row, frac=frac)
    return env


def run(fit):
    torch.set_num_threads(1)
    _,_,source,floor = REF.T.base.world("raw")
    source.dyn,digest = replay.dynamics(source,fit)
    controller = joblib.load(ROOT/"e225/feedback.joblib")
    bank = REF.bank()
    with np.load(REF.OUT/"calibration.npz") as z:
        ref = dict(z)
    with np.load(replay.prev.old.OUT/"cutoffs.npz") as z:
        cuts = dict(z)
    with np.load(ROOT/f"e1131/dev_{fit}.npz") as previous:
        days = previous["day"]
        assert previous["sha256"].item()==digest
    train = ref["day"]
    assert len(train)==81 and len(days)==27 and not set(days)&set(train)
    clock = np.mean([source.day_data[d]["frac"] for d in train],axis=0)
    episodes = [(d,m) for d in days for m in range(5)]
    paths, choices, schedules = [], [], []
    for mode in WORLDS:
        env = environment(source, mode, days, clock)
        obs = env.reset(episodes*len(RULES))
        trace, actions = replay.prev.old.replay_rules(env,floor,controller,obs,RULES,bank,ref,cuts,{},len(episodes))
        uniform = replay.uniform(env,controller,floor,days)
        if mode=="recorded":
            with np.load(ROOT/f"e1131/dev_{fit}.npz") as original:
                for key,value in (("actions",actions),("trace",trace)):
                    np.testing.assert_array_equal(original[key], value)
            with np.load(ROOT/f"e1132/fit_{fit}.npz") as original:
                np.testing.assert_array_equal(original["u"],uniform)
        paths.append(np.concatenate((trace,uniform)))
        choices.append(actions)
        schedules.append(np.stack([env.day_data[d]["frac"] for d in days]))
    labels = [arm for arm,_,_ in RULES]+["U"]*len(replay.DEPTH)
    setting = [q for _,q,_ in RULES]+list(replay.DEPTH)
    OUT.mkdir(parents=True,exist_ok=True)
    tmp = OUT/f"fit_{fit}.part.npz"
    np.savez_compressed(tmp,trace=paths,actions=choices,frac=schedules,day=days,fit=fit,
                        digest=digest,world=WORLDS,arm=labels,setting=setting)
    tmp.replace(OUT/f"fit_{fit}.npz")
    print(fit, "recorded replay exact and two new worlds complete",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("fit",type=int,choices=replay.prev.SEEDS)
    run(p.parse_args().fit)
