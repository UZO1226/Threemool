"""Sample frozen e74 policies on authorized dates using the original daily environment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e76"))
import evaluate76 as e76
from fcsrl.utils import DeviceConfig
import darrow_env as de
sys.path.insert(0,str(HERE.parent/"e113"))
from fast_gbm import FastPredictor

ROOT=Path("/home/jio/fcsrl_src/results")
OUT=ROOT/"e170/main"
WORLDS=("e63","prefix148")
METHODS=("ppolag","fcsrl")
SCALES=(800,900,1000,1100,1250)
G={}


class FastDynamics(de.Dynamics):
    def __init__(self,path):
        super().__init__(path)
        self.predictor=FastPredictor(self.models)

    def step(self,state,exo,zone,previous,member):
        x=np.column_stack([state,exo,zone/1000,previous/1000])
        return np.clip(state+self.predictor(x,member),0,self.hi)


def setup():
    torch.set_num_threads(1)
    threadpool_limits(1)
    DeviceConfig().select_device(-1)
    fold=ROOT/"e139/main/prefix148/prepared"
    manifest=json.loads((fold/"manifest.json").read_text())
    for filename in ("data.pkl","surrogate.pkl"):
        assert hashlib.sha256((fold/filename).read_bytes()).hexdigest()==manifest["hashes"][filename]
    pack=pd.read_pickle(fold/"data.pkl")
    start=pd.Timestamp("2021-05-06")
    dates=[d for d in pack["days"]["val"] if ((pd.Timestamp(d)-start).days//7) not in e76.E.HOLDOUT_BLOCKS]
    assert len(dates)==33 and min(dates)=="2021-10-01" and max(dates)=="2021-11-09"
    days={}
    for day in dates:
        g=pack["data"].loc[day]
        z=g[de.ZONES].to_numpy(float)
        assert np.all(z.sum(1)>1.)
        days[day]=dict(state=g[de.STATE].to_numpy(float),exo=g[de.EXO].to_numpy(float),
                       frac=z/z.sum(1,keepdims=True),air=g.air.to_numpy(float),zone=z)
    cfgs=[json.loads((e76.RUNS/f"{m}_s{s}"/"effective_config.json").read_text()) for m in METHODS for s in range(10)]
    cap=np.array(cfgs[0]["cap"])
    assert all(np.array_equal(cap,v["cap"]) and v["dev_days"]==146 for v in cfgs)
    paths={"e63":e76.E.PREPARED/"surrogate.pkl","prefix148":fold/"surrogate.pkl"}
    expected=json.loads((e76.E.PREPARED/"e63_manifest.json").read_text())["surrogate.pkl"]["sha256"]
    assert hashlib.sha256(paths["e63"].read_bytes()).hexdigest()==expected
    G.update(dates=dates,days=days,paths=paths,cap=cap,env={w:e76.V.DailyEnv74(days,FastDynamics(p),cap) for w,p in paths.items()})
    OUT.mkdir(parents=True,exist_ok=True)


def path_for(method,seed,world,scale):
    return OUT/f"{method}_{seed}_{world}_{scale}.npz"


def trajectories(agent,env,dates,seed,k,scale):
    torch.manual_seed(100000+1000*seed+k)
    act=lambda o:e76.scale_action(agent.act_sample(o),scale/1000.)
    _,states,air,zones=e76.V.rollout74(env,dates,act)
    np.testing.assert_allclose(air,zones.sum(-1),atol=1e-9,rtol=0)
    return air,states[:,:,0],states[:,:,2:].max(-1)


def check():
    setup()
    agent=e76.load_agent("fcsrl",0)
    dates=G["dates"][:1]
    for w in WORLDS:
        native=e76.V.DailyEnv74(G["days"],de.Dynamics(G["paths"][w]),G["cap"])
        slow=trajectories(agent,native,dates,0,0,1000)
        fast=trajectories(agent,G["env"][w],dates,0,0,1000)
        for a,b in zip(slow,fast):
            np.testing.assert_allclose(a,b,atol=1e-9,rtol=0)
    print("Native trajectories and air limits agree on both worlds.")


def evaluate(key):
    method,seed=key
    agent=e76.load_agent(method,seed)
    for world in WORLDS:
        for scale in SCALES:
            path=path_for(method,seed,world,scale)
            if path.exists():
                continue
            traces=[trajectories(agent,G["env"][world],G["dates"],seed,k,scale) for k in range(3)]
            air,nh4,do=map(np.stack,zip(*traces))
            assert air.shape==(3,165,95)
            tmp=path.with_suffix(".partial.npz")
            np.savez_compressed(tmp,dates=G["dates"],air=air,nh4=nh4,do=do)
            tmp.replace(path)
            print("completed",path.stem,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["check","run"])
    p.add_argument("--jobs",type=int,default=4)
    args=p.parse_args()
    if args.mode=="check":
        check()
    else:
        with ProcessPoolExecutor(args.jobs,initializer=setup) as pool:
            list(pool.map(evaluate,[(m,s) for s in range(10) for m in METHODS]))
