"""Branch at 60 minutes after each guarded 45-minute request."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e641 import midpoint as prev

first,pi = prev.first,prev.pi
PROJECT = "e642_midpoint_followup"


def endpoints(root,key,bits,code):
    seed,stage,world = key
    with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_{world}.npz") as f:
        actions,paths = f["actions"],f["paths"]
        np.testing.assert_array_equal(f["code"],code)
    rr = np.arange(len(code))
    pairs = []
    for side in (0,1):
        for high in (0,1):
            prefix = bits[:,side] + 4*high
            tail = actions[7+prefix,rr]
            use_high = (tail[:,1]==tail[:,4]) & (tail[:,0]<tail[:,1]) & (code>0)
            pairs.append(paths[prefix+8*use_high,rr])
    return np.stack(pairs)


def validate(trace,ref,code):
    rr = np.flatnonzero(code)
    t = np.where(code,16+6*((code-1)//3),120)
    before = np.arange(120)[None,:]<t[:,None]
    for branch in trace:
        np.testing.assert_array_equal(branch[before],ref[before])
    low,high = trace[:,rr,t[rr],0]
    base = ref[rr,t[rr],0]
    assert (low<=high).all() and ((base==low)|(base==high)).all()
    for k,flow in enumerate((low,high)):
        same = rr[base==flow]
        np.testing.assert_array_equal(trace[k,same],ref[same])


def run(root,seeds,pilot):
    dec = pd.read_csv(HERE.parent/"e638/decisions.csv").groupby(first.KEY)
    for seed in seeds:
        study = pi.HistoricalStudy(seed,root/PROJECT)
        pi.calendar_windows(study,("fit","check"))
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                key = seed,stage,world
                days,members,code,bits,ends,base_ends,off = prev.source(root,*key,dec)
                with np.load(root/prev.PROJECT/f"s{seed}"/f"{stage}_{world}.npz") as f:
                    middle,signal = f["trace"],f["signals"]
                ends60 = endpoints(root,key,bits,code)
                for i,side in enumerate(("low","high")):
                    validate(ends60[2*i:2*i+2],base_ends[i],code)
                    if pilot:
                        for k in (0,1):
                            direct,_ = prev.simulate(study,stage,world,code,bits,ends,side,high_at_60=bool(k))
                            np.testing.assert_array_equal(direct,ends60[2*i+k])
                dest = study.out/f"{stage}_{world}.npz"
                if dest.exists():
                    with np.load(dest) as f:
                        pair = f["pair"]
                        np.testing.assert_array_equal(f["day"],days)
                        np.testing.assert_array_equal(f["member"],members)
                        np.testing.assert_array_equal(f["code"],code)
                else:
                    result = []
                    for k in (0,1):
                        changed,repeat = prev.simulate(study,stage,world,code,bits,ends,"mid",high_at_60=bool(k))
                        np.testing.assert_array_equal(repeat,signal)
                        result.append(changed)
                    pair = np.stack(result)
                validate(pair,middle,code)
                for i in (0,1):
                    same = (middle==base_ends[i]).all(axis=(1,2))
                    np.testing.assert_array_equal(pair[:,same],ends60[2*i:2*i+2,same])
                if not dest.exists():
                    pi.publish(dest,day=days,member=members,code=code,pair=pair)
                print(seed,stage,world,"verified",flush=True)
                if pilot:
                    return


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    run(a.root,[a.seed] if a.seed is not None else range(10,15),a.pilot)
