"""Replay a 75-minute recovery correction along the previously chosen flow prefix."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e649 import endpoint
from e650 import combined_options as options

pi, policy = endpoint.pi, endpoint.policy
PROJECT = "e664_reached_recovery"


def logs():
    return (pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(policy.KEY),
            pd.read_csv(HERE.parent/"e647/decisions.csv").query("method=='both'").groupby(policy.KEY),
            pd.read_csv(HERE.parent/"e662/flow/decisions.csv").query("mode=='joint'").groupby(policy.KEY))


def branches(root,key,calendar,old,new):
    days,members,paths,off,_,_ = options.cell(root,key,calendar,old)
    ids = pd.MultiIndex.from_arrays([days,members],names=policy.ID)
    original = old.get_group(key).set_index(policy.ID).loc[ids]
    arms = new.get_group(key).set_index(policy.ID).loc[ids].arm.to_numpy()
    earlier = 2*original.parent.to_numpy()+original.bit.to_numpy()
    parent = np.where(arms<6,arms,earlier)
    suffix = Path(f"s{key[0]}")/f"{key[1]}_{key[2]}.npz"
    with np.load(root/endpoint.PROJECT/suffix) as archive:
        for name,value in (("day",days),("member",members)):
            np.testing.assert_array_equal(archive[name],value)
        code = archive["code"]
    rr = np.arange(len(arms))
    return days,members,code,off,paths[parent,rr],paths[6],paths[9],arms


def validate(path,audit,counts,code,ref,previous,old):
    direction,_ = endpoint.durations(path,code)
    np.testing.assert_array_equal(counts,endpoint.STEPS*(direction!=0))
    endpoint.validate(path,audit,counts,code,ref,direction)
    before = np.arange(120)<endpoint.offsets(code)[:,None]
    same = ((previous==ref).all(axis=2)|~before).all(axis=1)
    np.testing.assert_array_equal(path[same],old[same])
    return same


def run(root,seed,pilot):
    calendar,old,new = logs()
    study = pi.HistoricalStudy(seed,root/PROJECT)
    pi.calendar_windows(study,("fit","check"))
    for stage in ("fit","check"):
        for world in ("refit","raw"):
            key = seed,stage,world
            days,members,code,off,ref,previous,old_path,arms = branches(root,key,calendar,old,new)
            dest = study.out/f"{stage}_{world}.npz"
            if dest.exists():
                with np.load(dest) as ar:
                    for k,v in (("day",days),("member",members),("code",code),("arms",arms)):
                        np.testing.assert_array_equal(ar[k],v)
                    path,audit,counts = ar["trace"],ar["audit"],ar["counts"]
            else:
                path,audit,counts = endpoint.simulate(study,key,code,ref,"fixed")
            same = validate(path,audit,counts,code,ref,previous,old_path)
            if not dest.exists():
                pi.publish(dest,day=days,member=members,code=code,arms=arms,trace=path,audit=audit,counts=counts)
            print(*key, "verified", int((~same).sum()), "different prefixes",flush=True)
            if pilot:
                return


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    run(args.root,args.seed,args.pilot)
