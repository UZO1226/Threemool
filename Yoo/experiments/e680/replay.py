"""Reproduce admissible air delivery with explicit 30 and 45 minute inputs."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e666 import all_prefixes as native

pi = native.pi
PROJECT = "e680_physical_action_branches"


def simulate(study,world,dates,code,high30,allow_low,allow_high,arm,following=None,*,return_audit=False,choose_at=None,choose_first=None,after_supply=None):
    assert (allow_low|allow_high).all()
    assert np.isin(arm,np.arange(12)).all()
    start = np.where(code>0,12+6*((code-1)//3),200)
    if choose_first is not None:
        high30 = high30.copy()
    rank = arm//4
    high60 = (arm//2)%2==1
    correct = arm%2==1
    sign = np.zeros(len(code))
    before_base = np.zeros(len(code))
    before_goal = np.zeros(len(code))
    ends = np.full((len(code),2),np.nan)

    guarded_base = None

    def target(t,obs,history,base,goal):
        nonlocal guarded_base
        if after_supply is not None:
            guarded_base = base
        if choose_first is not None:
            rows = np.flatnonzero(start+2==t)
            if len(rows):
                decision = choose_first(rows,history[-2][rows],history[-1][rows])
                assert decision.shape==rows.shape and np.isin(decision,(0,1)).all()
                high30[rows] = decision
        if choose_at is not None:
            for offset,choices,count in ((3,rank,3),(4,high60,2),(5,correct,2)):
                rows = np.flatnonzero(start+offset==t)
                if len(rows):
                    # Deliver only the two actual readings preceding this supply decision.
                    picked = choose_at(15*offset,rows,history[-2][rows],history[-1][rows])
                    assert picked.shape==rows.shape and np.isin(picked,np.arange(count)).all()
                    choices[rows] = picked
        after = t-start-5
        now = after==0
        sign[now] = np.sign(obs[now,0].astype(float)-native.endpoint.SETPOINT)
        on = correct & (after>=0) & (after<native.endpoint.STEPS)
        goal[after>=0] = base[after>=0]
        goal[on] = np.clip(base[on]+sign[on]*pi.LIMIT,0,pi.AIR_MAX)
        return goal

    def select(t,obs,history,base,goal,candidate,accepted):
        delta = t-start
        use = (delta==0)&(candidate<base)
        for minute,high in ((2,high30),(3,~allow_low|((rank==1)&allow_high)),(4,high60)):
            at = delta==minute
            use[at] = np.where(high[at],candidate[at]>base[at],candidate[at]<base[at])
        at = delta==3
        feasible = np.where(accepted[at],candidate[at],base[at])
        low,high = np.minimum(feasible,base[at]),np.maximum(feasible,base[at])
        ends[at,0] = np.where(allow_low[at],low,high)
        ends[at,1] = np.where(allow_high[at],high,low)
        before_base[at] = base[at]
        before_goal[at] = pi.limits(base[at],goal[at],"both")
        return use | (delta>=5)

    def midpoint(t,env,obs,actor,command,guard):
        rows = np.flatnonzero((start+3==t)&(rank==2))
        if not len(rows):
            return command
        goal,base = before_goal[rows],before_base[rows]
        prop = pi.request_for(goal,base,actor.dtype)
        prop = np.where(goal!=base,prop,actor[rows])
        midpoint_air = (pi.old.action_to_air(actor[rows])+pi.old.action_to_air(prop))*.5
        req = actor.copy()
        req[rows] = pi.old.air_to_action(midpoint_air).astype(actor.dtype)
        guarded,_ = guard(obs,req,env)
        air = pi.old.action_to_air(guarded[rows])
        low,high = ends[rows].T
        np.testing.assert_array_equal(pi.old.action_to_air(command[rows]),low)
        accepted = rows[(low<high)&(air>=low)&(air<=high)]
        command[accepted] = guarded[accepted]
        return command

    def final_command(t,env,obs,actor,command,guard):
        selected = midpoint(t,env,obs,actor,command,guard)
        base = pi.old.action_to_air(selected) if guarded_base is None else guarded_base
        return after_supply(t,env,obs,actor,selected,guard,base)

    trace,audit = pi.simulate(study,world,dates,code,"both",initial_pulse=False,following=following,
                          flow_target=target,recovery_switch=select,after_command=midpoint if after_supply is None else final_command)
    assert np.isfinite(trace).all() and np.isfinite(ends[code>0]).all()
    if return_audit:
        return trace,ends,audit
    return trace,ends


def source(root,key,logs):
    day,member,code,_,off,release,_ = native.sources(root,key,logs)
    seed,stage,world = key
    suffix = Path(f"s{seed}")/f"{stage}_{world}.npz"
    with np.load(root/"e624_ranked_recovery_branches"/suffix) as f:
        mask = f["masks"]
        np.testing.assert_array_equal(f["code"],code)
    direction = mask%2
    assert (direction==direction[:,:1]).all()
    high = (mask&2)>0
    with np.load(root/"e641_guarded_midpoint"/suffix) as f:
        bounds = f["ends"]
    with np.load(root/native.PROJECT/suffix) as f:
        expected = np.stack((release,f["traces"]),axis=1).reshape(12,*off.shape)
    return day,code,direction[:,0].astype(bool),(~high).any(axis=1),high.any(axis=1),bounds,expected


def run(root,seed,pilot,wide):
    study = pi.HistoricalStudy(seed,root/PROJECT)
    pi.calendar_windows(study,("fit","check"))
    logs = native.reached.logs()
    records = []
    batch_checks = []
    for stage in (("fit",) if pilot else ("fit","check")):
        dates = list(study.dates[stage])
        for world in ("raw","refit"):
            day,code,first,low,high,expected_bounds,paths = source(root,(seed,stage,world),logs)
            rows = np.arange(len(code))
            np.testing.assert_array_equal(day,np.repeat(dates,5))
            rotations = (2 if wide else 1) if pilot else 12
            count = rotations if wide else 1
            for offset in range(0,rotations,count):
                arms = (rows[None,:]+np.arange(offset,offset+count)[:,None])%12
                commands = [np.tile(col,count) for col in (code,first,low,high)]
                out,ends = simulate(study,world,dates*count,*commands,arms.ravel())
                active_ends = ends[commands[0]>0]
                target_ends = np.tile(expected_bounds[code>0],(count,1))
                trial = out.reshape(count,len(rows),120,3)
                target = paths[arms,rows]
                if wide:
                    batch_checks.append(dict(seed=seed,stage=stage,world=world,batch_rows=len(out),
                        differing_bounds=int(np.sum(active_ends!=target_ends)),bounds_count=active_ends.size,
                        max_bound_change=np.abs(active_ends-target_ends).max(),
                        differing_values=int(np.sum(trial!=target)),values=target.size,
                        air_max=np.abs(trial[...,0]-target[...,0]).max()))
                    continue
                np.testing.assert_array_equal(active_ends,target_ends)
                np.testing.assert_array_equal(trial,target)
                for k in range(offset,offset+count):
                    records.append(dict(seed=seed,stage=stage,world=world,k=k,rows=len(rows),
                                        active=sum(code>0),batch=count))
            if wide:
                print(batch_checks[-1],flush=True)
            else:
                print(seed,stage,world,len(rows),rotations,"matched rotations",flush=True)
            if not pilot:
                pd.DataFrame(records[-rotations:]).to_csv(study.out/f"{stage}_{world}.csv",index=False)
    if wide:
        pd.DataFrame(batch_checks).to_csv(study.out/"batch_probe.csv",index=False)
    if not pilot:
        pd.DataFrame(records).to_csv(study.out/"validation.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--seed",required=True,type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--wide",action="store_true")
    args=p.parse_args()
    if args.wide and not args.pilot:
        p.error("batch size comparison requires --pilot")
    run(args.root,args.seed,args.pilot,args.wide)
