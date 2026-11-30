"""Evaluate fixed PPO-Lag and FCSRL policies on two development simulators."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("experiment155",HERE.parent/"e155/run.py")
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
sys.path.insert(0,str(HERE.parent/"e113"))
from fast_gbm import FastPredictor

ROOT=old.RES
OUT=ROOT/"e169/main"
SCALES=(800,900,1000,1100,1250)
METHODS=("ppo","fcsrl")
WORLDS=("v11","past148")
G={}


class FastDynamics(old.DE.Dynamics):
    def __init__(self,path):
        super().__init__(path)
        self.predictor=FastPredictor(self.models)

    def step(self,state,exo,zone,prev,member):
        x=np.column_stack([state,exo,zone/1000,prev/1000])
        return np.clip(state+self.predictor(x,member),0,self.hi)


def setup():
    torch.set_num_threads(1)
    threadpool_limits(1)
    old.base.DeviceConfig().select_device(-1)
    prep=ROOT/"e139/main/prefix148/prepared"
    paths={"past148":prep/"surrogate.pkl","v11":old.PREP/"surrogate.pkl"}
    info=json.loads((prep/"manifest.json").read_text())
    assert hashlib.sha256((prep/"data.pkl").read_bytes()).hexdigest()==info["hashes"]["data.pkl"]
    assert old.sha(paths["past148"])==info["hashes"]["surrogate.pkl"]
    assert old.sha(paths["v11"])==json.loads((ROOT/"e50/main/manifest.json").read_text())["input_sha256"]["surrogate.pkl"]
    splits,days=old.DE.load_days(prep/"data.pkl")
    dates=splits["val"]
    assert len(dates)==40 and str(dates[0])=="2021-10-01" and str(dates[-1])=="2021-11-09"
    G.update(dates=dates,env={w:old.DE.BatchEnv(days,FastDynamics(p)) for w,p in paths.items()},
             config=old.base.common.config(66))
    OUT.mkdir(parents=True,exist_ok=True)


def rollout(method,seed,world,scale,agent):
    env=G["env"][world]
    def action(obs):
        return old.scale_action(agent.act_det(obs)[:,0],scale)
    _,logs=old.rollout_log(env,G["dates"],action)
    if world=="v11" and scale==1000:
        ref=ROOT/f"e155/main/log_train_v11_{method}_s{seed}_none_1000.npz"
        with np.load(ref) as source:
            mask=np.isin(source["day"],logs["day"])
            for k in ("day","member","v_nh4","v_do"):
                np.testing.assert_array_equal(source[k][mask],logs[k])
            for k in ("nh4","do","air"):
                np.testing.assert_allclose(logs[k],source[k][mask],atol=.01 if k=="air" else 1e-5,rtol=1e-7)
    return logs


def job(key,smoke=False):
    method,seed=key
    agent=old.base.common.make_agent(method,seed,old.PREP,G["config"])
    agent.load(old.RUNS/method/f"seed_{seed}"/"model_final")
    for world in WORLDS[:1] if smoke else WORLDS:
        for scale in (1000,) if smoke else SCALES:
            path=OUT/f"{method}_{seed}_{world}_{scale}.npz"
            if path.exists() and not smoke:
                continue
            logs=rollout(method,seed,world,scale,agent)
            tmp=path.with_suffix(".partial.npz")
            np.savez_compressed(tmp,**logs)
            tmp.replace(path)
            print("completed",path.stem,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["check","run"])
    p.add_argument("--jobs",type=int,default=4)
    args=p.parse_args()
    if args.mode=="check":
        setup()
        job(("ppo",0),True)
    else:
        with ProcessPoolExecutor(args.jobs,initializer=setup) as pool:
            list(pool.map(job,[(m,s) for s in range(5) for m in METHODS]))
