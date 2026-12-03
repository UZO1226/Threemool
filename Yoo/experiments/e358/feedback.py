"""Nudge guarded FCSRL flow toward a measured-delivery ammonia PI target."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e350"))
from recovery import (AIR_MAX, HistoricalStudy, KEYS, WORLDS, calendar_windows, continue_env, factor,
                      old, publish, recovery_brake, schedule)

PROJECT = "e358_bounded_ammonia_pi"
ARMS = ("both", "cut", "raise")
LIMIT = .05 * AIR_MAX


def pi_target(prev_air, nh, prev_nh):
    return np.clip(prev_air + 4000*(nh-prev_nh) + 1600*(nh-3.2), 0., AIR_MAX)


def limits(base, target, arm):
    low = 0. if arm == "raise" else -LIMIT
    high = 0. if arm == "cut" else LIMIT
    return base + np.clip(target-base, low, high)


def inside(change, wanted):
    return (change*wanted > 0.) & (np.abs(change) <= np.abs(wanted))


def request_for(wanted, base, dtype):
    action = old.air_to_action(wanted).astype(dtype)
    actual = old.action_to_air(action)
    overshoot = ((wanted-base)*(actual-wanted) > 0.)
    action[overshoot] = np.nextafter(action[overshoot],old.air_to_action(base[overshoot]).astype(dtype))
    return action


@torch.no_grad()
def simulate(study, world, dates, codes, arm, *, check_candidate=None, oxygen_target=None, initial_pulse=True, recovery_switch=None, recovery_weight=None, following=None, flow_target=None, after_command=None):
    env = study.envs[world]
    env.reset(old.all_episodes(dates,5))
    guard = recovery_brake(study.forecast)
    cutoff = np.where(codes>0,6*((codes-1)//3)+12,120)
    audit = np.full((len(codes),120,3),np.nan)
    prev_nh = env.obs()[:,0].astype(float)
    prev_do = env.obs()[:,2:5].max(axis=1).astype(float) if oxygen_target is not None else None
    values = []
    for t in range(120):
        if t == 95:
            env = continue_env(env,study.days,following=following)
        obs = env.obs()
        nh = obs[:,0].astype(float)
        oxygen = obs[:,2:5].max(axis=1).astype(float) if oxygen_target is not None else None
        actor = study.agent.act_det(obs)[:,0]
        original = schedule(actor,factor(codes,t)) if initial_pulse else actor.copy()
        command,_ = guard(obs,original,env)
        active = t >= cutoff
        if active.any():
            np.testing.assert_array_equal(original[active],actor[active])
            base = old.action_to_air(command)
            if oxygen_target is None:
                goal = pi_target(env.prev_air,nh,prev_nh)
            else:
                goal = oxygen_target(env.prev_air, nh, prev_nh, oxygen, prev_do)
            if flow_target is not None:
                goal = flow_target(t, obs, values, base, goal)
            wanted = limits(base,goal,arm)
            if recovery_weight is not None:
                weight = recovery_weight(t)
                wanted = np.where(weight == 1, wanted, base + weight * (wanted - base))
            proposed = original.copy()
            allowed = active & (wanted!=base)
            proposed[allowed] = request_for(wanted[allowed],base[allowed],actor.dtype)
            alternate,_ = guard(obs,proposed,env)
            candidate = old.action_to_air(alternate)
            choose = allowed & inside(candidate-base,wanted-base)
            if recovery_switch is not None:
                choose &= recovery_switch(t, obs, values, base, goal, candidate, choose)
            if check_candidate is not None and choose.any():
                choose = check_candidate(t, env, obs, command, alternate, choose)
            command[choose] = alternate[choose]
            audit[active,t] = np.column_stack((base,goal,candidate))[active]
        if after_command is not None:
            command = after_command(t, env, obs, actor, command, guard)
        _,_,_,_,info = env.step(command)
        np.testing.assert_array_equal(info["air"],old.action_to_air(command))
        values.append(np.column_stack((info["air"],env.state[:,0],env.state[:,2:].max(axis=1))))
        prev_nh = nh
        prev_do = oxygen
    return np.stack(values,axis=1),audit


def verify(trace, audit, codes, original, arm):
    assert trace.shape == audit.shape == original.shape == (60,120,3)
    assert np.isfinite(trace).all()
    for i,code in enumerate(codes):
        end = 6*((int(code)-1)//3)+12 if code else 120
        np.testing.assert_array_equal(trace[i,:end], original[i,:end])
        assert np.isnan(audit[i,:end]).all() and np.isfinite(audit[i,end:]).all()
        if not code:
            continue
        a = trace[i,:,0]
        nh = trace[i,:,1].astype(np.float32).astype(float)
        base,goal,other = audit[i,end:].T
        target = np.clip(a[end-1:-1]+4000*(nh[end-1:-1]-nh[end-2:-2])+1600*(nh[end-1:-1]-3.2),0.,AIR_MAX)
        np.testing.assert_allclose(goal,target,rtol=0,atol=1e-9)
        lo = np.maximum(base-LIMIT,np.minimum(base,goal)) if arm!="raise" else base
        hi = np.minimum(base+LIMIT,np.maximum(base,goal)) if arm!="cut" else base
        accepted = (other>=lo) & (other<=hi)
        np.testing.assert_array_equal(a[end:],np.where(accepted,other,base))
        changed = np.flatnonzero(a[end:]!=base)
        first = end+changed[0] if len(changed) else 120
        np.testing.assert_array_equal(trace[i,:first],original[i,:first])


def run(root, seed):
    base = np.array([1000., 1000., 8800.])
    goal = pi_target(base,np.array([3.2,2.2,4.2]),np.array([3.2,2.2,4.2]))
    np.testing.assert_allclose(limits(base,goal,"both"),[1000.,550.,9000.])
    study = HistoricalStudy(seed,root/PROJECT)
    calendar_windows(study,("fit","check"))
    with (study.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for stage in ("fit","check"):
            dates=study.dates[stage]
            for world in WORLDS:
                cell=Path(f"s{seed}")/stage/world
                with np.load(root/"e325_overnight"/cell/"interleaved.npz") as f:
                    day,member,codes=(f[k] for k in ("day","member","code"))
                    np.testing.assert_array_equal(day,np.repeat(dates,5))
                    np.testing.assert_array_equal(member,np.tile(np.arange(5),len(dates)))
                    original=np.stack([f[k] for k in KEYS],axis=-1)
                folder=study.out/stage/world
                folder.mkdir(parents=True,exist_ok=True)
                for arm in ARMS:
                    dest=folder/(arm+".npz")
                    if dest.exists():
                        with np.load(dest) as f:
                            for k,v in (("day",day),("member",member),("code",codes)):
                                np.testing.assert_array_equal(f[k],v)
                            trace,audit=f["trace"],f["audit"]
                    else:
                        trace,audit=simulate(study,world,dates,codes,arm)
                    verify(trace,audit,codes,original,arm)
                    if not dest.exists():
                        publish(dest,day=day,member=member,code=codes,trace=trace,audit=audit)
                    print(seed,stage,world,arm,"verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    args=p.parse_args()
    run(args.root,args.seed)
