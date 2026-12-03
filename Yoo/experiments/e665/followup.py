"""Apply the bounded recovery on the other executable 60-minute flow."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e664 import reached

pi, endpoint, policy = reached.pi, reached.endpoint, reached.policy
PROJECT = "e665_crossed_second_recovery"


def context(root,key,inputs):
    calendar,old,new = inputs
    days,members,paths,neutral,_,_ = reached.options.cell(root,key,calendar,old)
    index = pd.MultiIndex.from_arrays([days,members],names=policy.ID)
    g = old.get_group(key).set_index(policy.ID).loc[index]
    arm = new.get_group(key).set_index(policy.ID).loc[index].arm.to_numpy()
    current = np.where(arm<6,arm,2*g.parent.to_numpy()+g.bit.to_numpy())
    rows = np.arange(len(days))
    suffix = Path(f"s{key[0]}")/f"{key[1]}_{key[2]}.npz"
    with np.load(root/reached.PROJECT/suffix) as f:
        for k,v in (("day",days),("member",members),("arms",arm)):
            np.testing.assert_array_equal(f[k],v)
        code,corrected = f["code"],f["trace"]
    original,other = paths[current,rows],paths[current^1,rows]
    fork = endpoint.offsets(code)-1
    before = np.arange(120)<fork[:,None]
    np.testing.assert_array_equal(original[before],other[before])
    live = np.flatnonzero(code)
    gap = (other[live,fork[live],0]-original[live,fork[live],0])*(1-2*(current[live]%2))
    assert (gap>=0).all()
    return days,members,code,current,neutral,original,corrected,other


def run(root,seed,pilot):
    study = pi.HistoricalStudy(seed,root/PROJECT)
    pi.calendar_windows(study,("fit","check"))
    inputs = reached.logs()
    for stage in ("fit","check"):
        for world in ("refit","raw"):
            key = seed,stage,world
            days,members,code,current,_,original,corrected,other = context(root,key,inputs)
            dest = study.out/f"{stage}_{world}.npz"
            if dest.exists():
                with np.load(dest) as f:
                    for k,v in (("day",days),("member",members),("code",code),("current",current)):
                        np.testing.assert_array_equal(f[k],v)
                    trace,audit,counts = f["trace"],f["audit"],f["counts"]
            else:
                trace,audit,counts = endpoint.simulate(study,key,code,other,"fixed")
            same = reached.validate(trace,audit,counts,code,other,original,corrected)
            np.testing.assert_array_equal(other[same],original[same])
            if not dest.exists():
                pi.publish(dest,day=days,member=members,code=code,current=current,trace=trace,audit=audit,counts=counts)
            print(*key, int((~same).sum()), "distinct second deliveries verified",flush=True)
            if pilot:
                return


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    run(args.root,args.seed,args.pilot)
