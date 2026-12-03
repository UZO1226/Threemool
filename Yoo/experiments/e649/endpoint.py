"""Run a bounded ammonia recovery correction until the observed setpoint crossing."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e648 import return_flow as previous

pi,policy = previous.pi, previous.policy
PROJECT = "e649_ammonia_recovery_duration"
SETPOINT = 3.2
STEPS = 6
MODES = ("fixed","endpoint","rotated")


def offsets(code):
    return np.where(code,17+6*((code-1)//3),200)


def durations(fixed,code):
    out = np.zeros(len(code),int)
    sign = np.zeros(len(code),int)
    for i in np.flatnonzero(code):
        t = offsets(code)[i]
        errors = fixed[i,t-1:t+STEPS-1,1].astype("f4").astype(float)-SETPOINT
        sign[i] = np.sign(errors[0])
        hits = np.flatnonzero(sign[i]*errors<=0)
        out[i] = hits[0] if len(hits) else STEPS
    return sign,out


def rotate(days,members,direction,duration):
    rotated = duration.copy()
    groups = pd.DataFrame({"day":days,"direction":direction}).groupby(["day","direction"]).indices
    for group in groups.values():
        order = group[np.argsort(members[group])]
        rotated[order] = np.roll(duration[order],1)
        np.testing.assert_array_equal(np.sort(rotated[order]),np.sort(duration[order]))
    return rotated


def simulate(study,key,code,reference,mode,assigned=None):
    _,stage,world = key
    fork = offsets(code)
    rr = np.arange(len(code))
    direction = np.zeros(len(code),int)
    open_loop = np.zeros(len(code),bool)
    counts = np.zeros(len(code),int)
    before_goal = np.zeros(len(code))
    before_base = np.zeros(len(code))

    def target(t,obs,history,base,goal):
        delta = t-fork
        start = delta==0
        error = obs[:,0].astype(float)-SETPOINT
        direction[start] = np.sign(error[start]).astype(int)
        open_loop[start] = direction[start]!=0
        if mode=="endpoint":
            open_loop[(delta>0)&(direction*error<=0)] = False
        duration = assigned if mode=="rotated" else STEPS
        active = (delta>=0)&(delta<duration)&open_loop
        counts[active]+=1
        where = delta>=0
        goal[where] = base[where]
        goal[active] = np.clip(base[active]+direction[active]*pi.LIMIT,0,pi.AIR_MAX)
        return goal

    def select(t,obs,history,base,goal,candidate,accepted):
        # Before the fork, reconstruct the published decisions from reachable commands.
        before_goal[:] = pi.limits(base,goal,"both")
        before_base[:] = base
        return (t>=fork) | (candidate==reference[:,t,0])

    def prefix(t,env,obs,actor,command,guard):
        before = t<fork
        expected = reference[:,t,0]
        mismatch = rr[before & (pi.old.action_to_air(command)!=expected)]
        if len(mismatch):
            assert (t==fork[mismatch]-2).all()
            goal,base = before_goal[mismatch],before_base[mismatch]
            alt = pi.request_for(goal,base,actor.dtype)
            alt = np.where(goal!=base,alt,actor[mismatch])
            m = .5*(pi.old.action_to_air(alt)+pi.old.action_to_air(actor[mismatch]))
            req = actor.copy()
            req[mismatch] = pi.old.air_to_action(m).astype(actor.dtype)
            guarded,_ = guard(obs,req,env)
            command[mismatch] = guarded[mismatch]
        np.testing.assert_array_equal(pi.old.action_to_air(command[before]),expected[before])
        return command

    trace,audit = pi.simulate(study,world,study.dates[stage],code,"both",initial_pulse=False,
                              recovery_switch=select,flow_target=target,after_command=prefix)
    return trace,audit,counts


def validate(trace,audit,count,code,reference,direction):
    t = offsets(code)
    delta = np.arange(120)-t[:,None]
    pre = delta<0
    np.testing.assert_array_equal(trace[pre],reference[pre])
    live = ~pre
    base,goal,candidate = audit[live].T
    operating = (delta<count[:,None]) & live
    sign = np.broadcast_to(direction[:,None],delta.shape)[live]
    target = np.where(operating[live],np.clip(base+pi.LIMIT*sign,0,pi.AIR_MAX),base)
    np.testing.assert_array_equal(target,goal)
    sent = np.where(pi.inside(candidate-base,target-base),candidate,base)
    np.testing.assert_array_equal(trace[:,:,0][live],sent)
    changed = np.zeros_like(live)
    changed[live] = sent!=base
    return changed.sum(axis=1)


def run(root,seed,pilot):
    calendar = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(policy.KEY)
    decisions = pd.read_csv(HERE.parent/"e647/decisions.csv").query("method=='both'").groupby(policy.KEY)
    study = pi.HistoricalStudy(seed,root/PROJECT)
    pi.calendar_windows(study,("fit","check"))
    for stage in ("fit","check"):
        for world in ("refit","raw"):
            key = seed,stage,world
            day,member,code,_,_,parent,bit,ref = previous.context(root,key,calendar,decisions)
            dest = study.out/f"{stage}_{world}.npz"
            if dest.exists():
                with np.load(dest) as data:
                    for col,value in (("day",day),("member",member),("code",code),("parent",parent),("bit",bit)):
                        np.testing.assert_array_equal(data[col],value)
                    paths,audits,counts = (data[col] for col in ("paths","audits","counts"))
            else:
                fixed = simulate(study,key,code,ref,"fixed")
                direction,endpoint = durations(fixed[0],code)
                assigned = rotate(day,member,direction,endpoint)
                runs = [fixed,simulate(study,key,code,ref,"endpoint"),simulate(study,key,code,ref,"rotated",assigned)]
                paths,audits,counts = map(np.stack,zip(*runs))
            direction,endpoint = durations(paths[0],code)
            rotated = rotate(day,member,direction,endpoint)
            np.testing.assert_array_equal(counts,np.stack((STEPS*(direction!=0),endpoint,rotated)))
            for path,audit,n in zip(paths,audits,counts):
                validate(path,audit,n,code,ref,direction)
                same = np.arange(120)<(offsets(code)+n)[:,None]
                np.testing.assert_array_equal(path[same],paths[0][same])
            for a,b in ((0,1),(0,2),(1,2)):
                same = counts[a]==counts[b]
                np.testing.assert_array_equal(paths[a,same],paths[b,same])
            if not dest.exists():
                pi.publish(dest,day=day,member=member,code=code,parent=parent,bit=bit,paths=paths,audits=audits,counts=counts)
            print(*key,"verified",flush=True)
            if pilot:
                return


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    run(args.root,args.seed,args.pilot)
