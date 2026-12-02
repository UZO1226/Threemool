"""Interchange water and actuator history once when a fixed 3-hour aeration pulse ends."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"e333"))
from commands import HistoricalStudy, WORLDS, continue_env, floors, old, publish, recovery_brake, request

PROJECT = "e336_state_crossover"
KEYS = ("air","nh4","max_do")
GROUPS = {"water": ("state",), "air_history": ("prev_air","prev_zone"),
          "both": ("state","prev_air","prev_zone")}


@torch.no_grad()
def simulate(study, world, dates, codes, levels, arm, targets):
    env = study.envs[world]
    env.reset(old.all_episodes(dates,5))
    guard = recovery_brake(study.forecast)
    cut = np.where(codes>0,6*((codes-1)//3)+12,120)
    fields = GROUPS["both"]
    water = env.state.copy()
    prior_air = env.prev_air.copy()
    prior_zone = env.prev_zone.copy()
    snapshots = dict(state=water,prev_air=prior_air,prev_zone=prior_zone)
    values = []
    for t in range(120):
        if t == 95:
            env = continue_env(env,study.days)
        rows = cut==t
        if rows.any():
            for field in fields:
                snapshots[field][rows] = getattr(env,field)[rows]
            if arm != "neutral":
                for field in GROUPS[arm]:
                    getattr(env,field)[rows] = targets[field][rows]
        obs = env.obs()
        actor = study.agent.act_det(obs)[:,0]
        proposed = request(actor,codes,t,"neutral" if arm=="neutral" else "conditional",env.state,levels)
        command, _ = guard(obs,proposed,env)
        _,_,_,_,info = env.step(command)
        values.append(np.column_stack((info["air"],env.state[:,0],env.state[:,2:].max(axis=1))))
    return dict(day=np.repeat(dates,5), member=env.member.copy(), code=codes,
                **dict(zip(KEYS,np.stack(values,axis=1).transpose(2,0,1))), **snapshots)


def run(root, seed):
    study = HistoricalStudy(seed,root/PROJECT)
    for stage in ("fit","check"):
        dates = study.dates[stage]
        levels,_,_ = floors(study,stage,dates)
        for world in WORLDS:
            cell = Path(f"s{seed}")/stage/world
            dest = root/PROJECT/cell
            dest.mkdir(exist_ok=True,parents=True)
            with np.load(root/"e332_bounded_cuts"/cell/"conditional.npz") as f:
                factual = dict(f)
            with np.load(root/"e325_overnight"/cell/"neutral.npz") as f:
                baseline = dict(f)
            codes = factual["code"]
            cut = np.where(codes>0,6*((codes-1)//3)+12,120)
            pre = np.arange(120) < cut[:,None]
            target = first = None
            for arm in ("neutral",*GROUPS):
                p = dest/(arm+".npz")
                if not p.exists():
                    data = simulate(study,world,dates,codes,levels,arm,target)
                    check(data,arm,factual,baseline,pre,first)
                    publish(p,**data)
                with np.load(p) as f:
                    data = dict(f)
                check(data,arm,factual,baseline,pre,first)
                if arm=="neutral":
                    target = data
                elif first is None:
                    first = data
                print(seed,stage,world,arm,flush=True)


def check(data,arm,factual,baseline,pre,first):
    for k in ("day","member","code"):
        np.testing.assert_array_equal(data[k],factual[k])
    for k in KEYS:
        assert data[k].shape == pre.shape and np.isfinite(data[k]).all()
        if arm=="neutral":
            np.testing.assert_array_equal(data[k],baseline[k])
        else:
            np.testing.assert_array_equal(data[k][pre],factual[k][pre])
            if arm=="both":
                np.testing.assert_array_equal(data[k][~pre],baseline[k][~pre])
    if first is not None:
        for k in GROUPS["both"]:
            np.testing.assert_array_equal(first[k],data[k])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,required=True,choices=range(10,15))
    args=p.parse_args()
    dest=args.root/PROJECT/f"s{args.seed}"
    dest.mkdir(exist_ok=True,parents=True)
    with (dest/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(args.root,args.seed)
