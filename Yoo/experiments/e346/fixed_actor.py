"""Replace only the post-window actor proposal with its matched neutral value."""
import argparse
import fcntl
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e333"))
from commands import schedule
from overnight import HistoricalStudy, WORLDS, continue_env, calendar_windows, publish, recovery_brake
from grid_data import factor, park

PROJECT = "e346_fixed_actor"
KEYS = ("air","nh4","max_do")
ARMS = ("first","second","both")


@torch.no_grad()
def simulate(study, world, dates, codes, arm, anchor=None):
    env = study.envs[world]
    env.reset(park.choices.old.all_episodes(dates,5))
    guard = recovery_brake(study.forecast)
    start = 6*((codes-1)//3)
    rows,actors,changes = [],[],[]
    for t in range(120):
        if t==95:
            env=continue_env(env,study.days)
        obs=env.obs()
        live=study.agent.act_det(obs)[:,0]
        age=t-start
        if anchor is None:
            proposed=live
            actors.append(live.copy())
        else:
            active=(codes>0)&(age>=0)&(age<12)
            if arm=="first":
                active &= age<6
            elif arm=="second":
                active &= age>=6
            else:
                assert arm=="both"
            proposed=schedule(live,np.where(active,factor(codes,t),1000))
            post=(codes>0)&(age>=12)
            changes.append(post & (live!=anchor[:,t]))
            proposed[post]=anchor[post,t]
        action,_=guard(obs,proposed,env)
        _,_,_,_,info=env.step(action)
        np.testing.assert_array_equal(info["air"],park.choices.old.action_to_air(action))
        rows.append(np.column_stack((info["air"],env.state[:,0],env.state[:,2:].max(axis=1))))
    return np.stack(rows,axis=1),np.stack(actors if anchor is None else changes,axis=1)


def run(root,seed):
    study=HistoricalStudy(seed, root/PROJECT)
    calendar_windows(study,("fit","check"))
    with (study.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for stage in ("fit","check"):
            dates=study.dates[stage]
            for world in WORLDS:
                cell=Path(f"s{seed}")/stage
                old=root/"e325_overnight"/cell/world
                folder=study.out/stage/world
                folder.mkdir(exist_ok=True,parents=True)
                with np.load(old/"neutral.npz") as n, np.load(old/"interleaved.npz") as b, \
                        np.load(root/"e330_midpoint_opportunity"/cell/(world+".npz")) as f, \
                        np.load(root/"e344_pulse_halves"/cell/(world+".npz")) as s:
                    day,member,codes=(b[k] for k in ("day","member","code"))
                    np.testing.assert_array_equal(day,np.repeat(dates,5))
                    np.testing.assert_array_equal(member,np.tile(np.arange(5),len(dates)))
                    for data in (n,f,s):
                        np.testing.assert_array_equal(day,data["day"])
                        np.testing.assert_array_equal(member,data["member"])
                    for data in (f,s):
                        np.testing.assert_array_equal(codes,data["code"])
                    neutral,both=[np.stack([data[k] for k in KEYS],axis=-1) for data in (n,b)]
                    refs=dict(first=f["release"],second=s["late"],both=both)
                normal,anchor=simulate(study,world,dates,codes,"neutral")
                np.testing.assert_array_equal(normal,neutral)
                with np.load(root/"e333_command_balance"/cell/world/"neutral.npz") as archived:
                    np.testing.assert_array_equal(day,archived["day"])
                    np.testing.assert_array_equal(member,archived["member"])
                    np.testing.assert_array_equal(park.choices.old.action_to_air(anchor),archived["commands"][:,:,0])
                for arm in ARMS:
                    dest=folder/(arm+".npz")
                    if dest.exists():
                        with np.load(dest) as saved:
                            for k,v in (("day",day),("member",member),("code",codes)):
                                np.testing.assert_array_equal(saved[k],v)
                            trace,changes=saved["trace"],saved["changes"]
                    else:
                        trace,changes=simulate(study,world,dates,codes,arm,anchor)
                    assert trace.shape==neutral.shape and np.isfinite(trace).all()
                    prefix=np.arange(120) < np.where(codes>0,6*((codes-1)//3)+12,120)[:,None]
                    np.testing.assert_array_equal(trace[prefix],refs[arm][prefix])
                    assert not changes[prefix].any()
                    if not dest.exists():
                        publish(dest,day=day,member=member,code=codes,trace=trace,changes=changes)
                    print(seed,stage,world,arm,"verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    args=p.parse_args()
    run(args.root,args.seed)
