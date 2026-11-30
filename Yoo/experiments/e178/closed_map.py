"""Calibrate policy output using earlier closed-loop schedules, then run state feedback."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e174"))
from history import HistoryEnv, base, factory, fast, load_development, prep, root

OUT = root / "e178/main"
WORLDS = {"v11": prep, "past148": root / "e139/main/prefix148/prepared"}
GRID = np.linspace(0,1,101)
MAX_AIR = 9000.0


def knots(x, y):
    source = np.quantile(x,GRID)
    target = np.quantile(y,GRID)
    values, inverse = np.unique(source,return_inverse=True)
    mapped = np.bincount(inverse,weights=target) / np.bincount(inverse)
    assert (np.diff(mapped)>=0).all()
    return values, mapped


def apply(air, method, calibration):
    if method == "mean":
        return np.clip(air + calibration["shift"], 0, MAX_AIR)
    return np.interp(air,calibration["source"],calibration["target"])


def rollout(env, dates, agent, method="native", calibration=None):
    episodes = [(d,m) for d in dates for m in range(5)]
    obs = env.reset(episodes)
    data = {k:np.empty((len(episodes),env.T)) for k in ("air","proposed","nh4","do")}
    for t in range(env.T):
        action = np.asarray(agent.act_det(obs)[:,0],dtype=float)
        proposed = (np.clip(action,-1,1)+1)*(MAX_AIR/2)
        if method != "native":
            action = apply(proposed,method,calibration)/(MAX_AIR/2)-1
        obs,_,_,done,info = env.step(action)
        data["air"][:,t] = info["air"]
        data["proposed"][:,t] = proposed
        data["nh4"][:,t] = env.state[:,0]
        data["do"][:,t] = env.state[:,2:].max(axis=1)
    assert done and np.isfinite(list(data.values())).all()
    return dict(**data, day=np.array([d for d,_ in episodes]), member=np.array([m for _,m in episodes]))


def put(path, data):
    tmp=path.with_suffix(".partial.npz")
    np.savez_compressed(tmp,**data)
    tmp.replace(path)


def setup():
    torch.set_num_threads(1)
    base.DeviceConfig().select_device(-1)
    split,days=load_development(None)
    train,test=split["train"][:148],split["val"]
    assert len(train)==148 and train[-1]=="2021-09-30" and len(test)==40
    assert test[0]=="2021-10-01" and test[-1]=="2021-11-09" and not set(train)&set(test)
    env={w:HistoryEnv(days,fast.FastDynamics(p/"surrogate.pkl")) for w,p in WORLDS.items()}
    return train,test,env


def load(arm, seed):
    agent=factory(arm,seed,prep,base.common.config(66))
    agent.load(root/f"e174/main/{arm}/seed_{seed}/model_final")
    return agent


def native_check(raw,arm,seed,world):
    with np.load(root/f"e174/main/{arm}/seed_{seed}/{world}_off.npz") as ref:
        for k in ("nh4","do","air"):
            np.testing.assert_allclose(raw[k],ref[k],atol=1e-9,rtol=0)
        for k in ("day","member"):
            np.testing.assert_array_equal(raw[k],ref[k])


def check():
    k,v=knots(np.arange(101.),np.arange(101.)*2)
    np.testing.assert_allclose(np.interp([-1,50,500],k,v),[0,100,200])
    k,v=knots(np.zeros(101),np.arange(101.))
    np.testing.assert_allclose([k[0],v[0]],[0,50])
    _,dates,env=setup()
    native_check(rollout(env["v11"],dates,load("full",0)),"full",0,"v11")
    print("Endpoint, duplicate knots and 19,000 native feedback transitions checked",flush=True)


def run(seed):
    train,test,env=setup()
    agents={a:load(a,seed) for a in ("full","frozen")}
    folder=OUT/f"seed_{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    historical={a:rollout(env["v11"],train,agent)["air"] for a,agent in agents.items()}
    source,target=knots(historical["full"],historical["frozen"])
    cal=dict(source=source,target=target,shift=historical["frozen"].mean()-historical["full"].mean())
    put(folder/"calibration.npz",dict(**historical,**cal,dates=train))
    for w,world in env.items():
        for name in ("full","frozen","mean","mapped"):
            arm="frozen" if name=="frozen" else "full"
            method="native" if name in agents else name
            raw=rollout(world,test,agents[arm],method,cal)
            if method=="native":
                native_check(raw,arm,seed,w)
            put(folder/f"{w}_{name}.npz",raw)
        print("completed",seed,w,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("check","run"))
    parser.add_argument("--jobs",type=int,default=2)
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.mode=="check":
        check()
    else:
        with ProcessPoolExecutor(args.jobs) as pool:
            list(pool.map(run,range(8)))
