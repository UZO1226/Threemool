"""Replay the frozen two-stage controller and damp only its first return to baseline."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e643 import two_stage as policy

plant = policy.plant
first, prior, pi = plant.first, plant.prev, plant.prev.pi
PROJECT = "e648_measured_flow_return"


def context(root,key,calendar,decisions):
    days,members,code,off,_,paths = plant.load(root,key,calendar)
    _,_,_,bits,_,_,_ = prior.source(root,*key,calendar)
    index = pd.MultiIndex.from_arrays([days,members],names=policy.ID)
    g = decisions.get_group(key).set_index(policy.ID).loc[index]
    parent,bit = g.parent.to_numpy(),g.bit.to_numpy()
    ref = paths[2*parent+bit,np.arange(len(days))]
    return days,members,code,off,bits,parent,bit,ref


def simulate(study,stage,world,code,bits,parent,bit,weight):
    start = np.where(code,12+6*((code-1)//3),200)
    prefix = bits[np.arange(len(code)),(parent==1).astype(int)]
    signals = np.full((len(code),4),np.nan)
    want45,base45,high45 = np.zeros((3,len(code)))

    def target(t,obs,history,base,goal):
        at = start+5==t
        if at.any():
            previous = history[-1][at,0]
            bounded = pi.limits(base[at],previous,"both")
            goal[at] = base[at]+weight*(bounded-base[at])
            signals[at,:3] = np.column_stack((previous,base[at],goal[at]))
        return goal

    def select(t,obs,history,base,goal,candidate,accepted):
        lower = candidate<base
        use = (start==t) & lower
        for j in (0,1):
            at = start+2+j==t
            high = (prefix[at] & (1<<j))!=0
            use[at] = np.where(high,candidate[at]>base[at],lower[at])
        mid = (start+3==t) & (parent==2)
        want45[mid] = pi.limits(base[mid],goal[mid],"both")
        base45[mid] = base[mid]
        feasible = np.where(accepted[mid],candidate[mid],base[mid])
        high45[mid] = np.where(bits[mid,1] & 2,np.maximum(base[mid],feasible),np.minimum(base[mid],feasible))
        at = start+4==t
        use[at] = np.where(bit[at],candidate[at]>base[at],lower[at])
        at = start+5==t
        use[at] = True
        signals[at,3] = np.where(accepted[at],candidate[at],base[at])
        return use

    def interior(t,env,obs,actor,command,guard):
        at = np.flatnonzero((start+3==t)&(parent==2))
        if not len(at):
            return command
        request = actor.copy()
        other = pi.request_for(want45[at],base45[at],actor.dtype)
        other = np.where(want45[at]!=base45[at],other,actor[at])
        middle = (pi.old.action_to_air(actor[at])+pi.old.action_to_air(other))*.5
        request[at] = pi.old.air_to_action(middle).astype(actor.dtype)
        adjusted,_ = guard(obs,request,env)
        low = pi.old.action_to_air(command[at])
        flow = pi.old.action_to_air(adjusted[at])
        keep = (low<high45[at])&(flow>=low)&(flow<=high45[at])
        command[at[keep]] = adjusted[at[keep]]
        return command

    path,audit = pi.simulate(study,world,study.dates[stage],code,"both",initial_pulse=False,
                             recovery_switch=select,flow_target=target,after_command=interior)
    t = start+5
    after = (np.arange(120)[None,:]>t[:,None]) & (code[:,None]>0)
    np.testing.assert_array_equal(path[:,:,0][after],audit[:,:,0][after])
    return path,signals


def validate(path,signals,ref,code,weight):
    live = np.flatnonzero(code)
    t = np.where(code,17+6*((code-1)//3),120)
    prefix = np.arange(120)<t[:,None]
    np.testing.assert_array_equal(path[prefix],ref[prefix])
    assert np.isnan(signals[code==0]).all()
    previous,base,goal,sent = signals[live].T
    np.testing.assert_array_equal(previous,ref[live,t[live]-1,0])
    np.testing.assert_array_equal(base,ref[live,t[live],0])
    np.testing.assert_array_equal(sent,path[live,t[live],0])
    expected = base+weight*np.clip(previous-base,-450,450)
    np.testing.assert_allclose(goal,expected,atol=1e-9,rtol=0)
    assert ((sent==base)|pi.inside(sent-base,goal-base)).all()
    same = live[sent==base]
    np.testing.assert_array_equal(path[same],ref[same])


def run(root,seed,pilot):
    calendar = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(policy.KEY)
    decisions = pd.read_csv(HERE.parent/"e647/decisions.csv").query("method=='both'").groupby(policy.KEY)
    study = pi.HistoricalStudy(seed,root/PROJECT)
    pi.calendar_windows(study,("fit","check"))
    for stage in ("fit","check"):
        for world in ("refit","raw"):
            key = seed,stage,world
            day,member,code,_,bits,parent,bit,ref = context(root,key,calendar,decisions)
            dest = study.out/f"{stage}_{world}.npz"
            if pilot:
                base,s = simulate(study,stage,world,code,bits,parent,bit,0)
                validate(base,s,ref,code,0)
                np.testing.assert_array_equal(base,ref)
            if dest.exists():
                with np.load(dest) as data:
                    for k,v in (("day",day),("member",member),("code",code),("parent",parent),("bit",bit)):
                        np.testing.assert_array_equal(data[k],v)
                    traces,signals = data["traces"],data["signals"]
            else:
                runs = [simulate(study,stage,world,code,bits,parent,bit,w) for w in (.5,1.)]
                traces,signals = map(np.stack,zip(*runs))
            for path,s,w in zip(traces,signals,(.5,1.)):
                validate(path,s,ref,code,w)
            if not dest.exists():
                pi.publish(dest,day=day,member=member,code=code,parent=parent,bit=bit,traces=traces,signals=signals)
            print(*key,"verified",flush=True)
            if pilot:
                return


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    run(args.root,args.seed,args.pilot)
