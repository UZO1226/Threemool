"""Branch one transition before the first matched upward correction during recovery."""
import argparse
import fcntl
import sys
from pathlib import Path

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e333"))
from commands import HistoricalStudy, WORLDS, continue_env, factor, old, publish, recovery_brake, schedule
from overnight import calendar_windows

PROJECT="e348_preempt_recovery"
ARMS={"raise":1050,"lower":950}
KEYS=("air","nh4","max_do")


def intervention_step(codes, live, neutral):
    n=len(codes)
    time=np.arange(live.shape[1])
    age=time - (6*((codes-1)//3)+12)[:,None]
    up=(live[:,:,2]-live[:,:,1]) > 1e-6
    neutral_up=(neutral[:,:,2]-neutral[:,:,1]) > 1e-6
    # Consider t as the decision and t+1 as the baseline event.
    allowed=(codes[:,None]>0) & (age[:,:-1]>=0) & (age[:,:-1]<5)
    target=allowed & ~up[:,:-1] & up[:,1:] & ~neutral_up[:,1:]
    result=np.full(n,-1,int)
    seen=target.any(axis=1)
    result[seen]=target[seen].argmax(axis=1)
    return result


@torch.no_grad()
def simulate(study,world,dates,codes,step,milli):
    env=study.envs[world]
    env.reset(old.all_episodes(dates,5))
    guard=recovery_brake(study.forecast)
    trace,requests=[],[]
    for t in range(120):
        if t==95:
            env=continue_env(env,study.days)
        obs=env.obs()
        actor=study.agent.act_det(obs)[:,0]
        scale=factor(codes,t)
        assert (scale[step==t]==1000).all()
        scale[step==t]=milli
        proposal=schedule(actor,scale)
        command,_=guard(obs,proposal,env)
        _,_,_,_,info=env.step(command)
        np.testing.assert_array_equal(info["air"],old.action_to_air(command))
        trace.append(np.column_stack((info["air"],env.state[:,0],env.state[:,2:].max(axis=1))))
        requests.append(old.action_to_air(proposal))
    return np.stack(trace,axis=1),np.stack(requests,axis=1)


def check(trace,request,ref,commands,steps):
    t=np.arange(ref.shape[1])
    prefix=(t<steps[:,None]) | (steps[:,None]<0)
    np.testing.assert_array_equal(trace[prefix],ref[prefix])
    np.testing.assert_array_equal(request[prefix],commands[:,:,1][prefix])
    active=np.flatnonzero(steps>=0)
    same=active[trace[active,steps[active],0]==ref[active,steps[active],0]]
    np.testing.assert_array_equal(trace[same],ref[same])
    assert trace.shape==ref.shape==(60,120,3) and np.isfinite(trace).all()


def run(root,seed):
    study=HistoricalStudy(seed,root/PROJECT)
    calendar_windows(study,("fit","check"))
    with (study.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for stage in ("fit","check"):
            dates=study.dates[stage]
            for world in WORLDS:
                cell=Path(f"s{seed}")/stage/world
                command_dir=root/"e333_command_balance"/cell
                with np.load(command_dir/"original.npz") as a, np.load(command_dir/"neutral.npz") as b, \
                        np.load(root/"e325_overnight"/cell/"interleaved.npz") as f:
                    day,member,codes=[f[k] for k in ("day","member","code")]
                    np.testing.assert_array_equal(day,np.repeat(dates,5))
                    np.testing.assert_array_equal(member,np.tile(np.arange(5),len(dates)))
                    for data in (a,b):
                        np.testing.assert_array_equal(day,data["day"])
                        np.testing.assert_array_equal(member,data["member"])
                    np.testing.assert_array_equal(codes,a["code"])
                    cmd=a["commands"]
                    ref=np.stack([f[k] for k in KEYS],axis=-1)
                    np.testing.assert_array_equal(cmd[:,:,2],ref[:,:,0])
                    step=intervention_step(codes,cmd,b["commands"])
                folder=study.out/stage/world
                folder.mkdir(exist_ok=True,parents=True)
                for arm,milli in ARMS.items():
                    dest=folder/(arm+".npz")
                    if dest.exists():
                        with np.load(dest) as a:
                            for k,v in (("day",day),("member",member),("step",step),("code",codes)):
                                np.testing.assert_array_equal(a[k],v)
                            trace,request=a["trace"],a["requested"]
                    else:
                        trace,request=simulate(study,world,dates,codes,step,milli)
                    check(trace,request,ref,cmd,step)
                    if not dest.exists():
                        publish(dest,day=day,member=member,code=codes,step=step,trace=trace,requested=request)
                    print(seed,stage,world,arm,int((step>=0).sum()),"matched",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    args=p.parse_args()
    run(args.root,args.seed)
