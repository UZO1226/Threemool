"""Branch all five shielded final pulse deliveries from the identical water-controller prefix."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"e333"))
from commands import HistoricalStudy, WORLDS, continue_env, old, publish, recovery_brake

PROJECT="e339_last_delivery"
KEYS=("air","nh4","max_do")


@torch.no_grad()
def branch(study,world,dates,source,alternative):
    env=study.envs[world]
    env.reset(old.all_episodes(dates,5))
    guard=recovery_brake(study.forecast)
    code=source["code"]
    last=np.where(code>0,6*((code-1)//3)+11,120)
    values=[]
    for t in range(120):
        if t==95:
            env=continue_env(env,study.days)
        # Copy the recorded physical input without introducing a second action conversion.
        flow=source["air"][:,t].copy()
        at=t==last
        flow[at]=source["options"][at,t,alternative,2]
        after=t>last
        if after.any():
            obs=env.obs()
            actor=study.agent.act_det(obs)[:,0]
            action,_=guard(obs,actor,env)
            flow[after]=old.action_to_air(action)[after]
        zone=flow[:,None]*env.x["frac"][:,t]
        env.state=env.dyn.step(env.state,env.x["exo"][:,t],zone,env.prev_zone,env.member)
        env.prev_air,env.prev_zone=flow,zone
        env.t+=1
        values.append(np.column_stack((flow,env.state[:,0],env.state[:,2:].max(axis=1))))
    return np.stack(values,axis=1)


def verify(paths,source):
    real=np.stack([source[k] for k in KEYS],axis=-1)
    n=len(real)
    code=source["code"]
    last=np.where(code>0,6*((code-1)//3)+11,119)
    ids=np.arange(n)
    anchor=np.where(code>0,source["choice"][ids,last],0)
    assert paths.shape==(5,n,120,3) and np.isfinite(paths).all()
    np.testing.assert_array_equal(paths[anchor,ids],real)
    prefix=(np.arange(120)<last[:,None]) | (code[:,None]==0)
    flow=paths[:,ids,last,0]
    for j in range(5):
        np.testing.assert_array_equal(paths[j][prefix],real[prefix])
        np.testing.assert_array_equal(flow[j,code>0],source["options"][ids,last,j,2][code>0])
        for k in range(j):
            same=flow[k]==flow[j]
            np.testing.assert_array_equal(paths[j,same],paths[k,same])


def run(root,seed):
    study=HistoricalStudy(seed,root/PROJECT)
    for stage in ("fit","check"):
        dates=study.dates[stage]
        for world in WORLDS:
            cell=Path(f"s{seed}")/stage/world
            with np.load(root/"e337_pulse_tracking"/cell/"water.npz") as f:
                source=dict(f)
            np.testing.assert_array_equal(source["day"],np.repeat(dates,5))
            folder=root/PROJECT/cell
            folder.mkdir(parents=True,exist_ok=True)
            path=folder/"alternatives.npz"
            if not path.exists():
                paths=np.stack([branch(study,world,dates,source,j) for j in range(5)])
                verify(paths,source)
                publish(path,paths=paths,day=source["day"],member=source["member"],code=source["code"])
            with np.load(path) as data:
                for k in ("day","member","code"):
                    np.testing.assert_array_equal(data[k],source[k])
                verify(data["paths"],source)
            print(seed,stage,world,"verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,required=True,choices=range(10,15))
    a=p.parse_args()
    dest=a.root/PROJECT/f"s{a.seed}"
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(a.root,a.seed)
