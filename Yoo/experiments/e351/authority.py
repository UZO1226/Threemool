"""Measure deliverable changes under two request references without altering recovery."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e350"))
from recovery import HistoricalStudy, WORLDS, old, publish, recovery_brake, simulate
from darrow_env import AIR_MAX

PROJECT="e351_recovery_authority"


def candidates(actor,base):
    relative=old.scale(actor,1050).astype(actor.dtype)
    target=old.air_to_action(np.minimum(AIR_MAX,1.05*base)).astype(actor.dtype)
    # Preserve the very same floating-point request for equal physical references.
    identical=old.action_to_air(actor)==base
    target[identical]=relative[identical]
    return relative,target


def run(root,seed):
    study=HistoricalStudy(seed,root/PROJECT)
    with (study.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for stage in ("fit","check"):
            for world in WORLDS:
                cell=Path(f"s{seed}")/stage/world
                source=root/"e350_ammonia_recovery"/cell/"repay.npz"
                with np.load(source) as f:
                    day,member,codes,ref,ledger=[f[k] for k in ("day","member","code","trace","ledger")]
                folder=root/PROJECT/cell
                folder.mkdir(exist_ok=True,parents=True)
                dest=folder/"candidates.npz"
                if dest.exists():
                    with np.load(dest) as data:
                        for k,v in (("day",day),("member",member),("code",codes)):
                            np.testing.assert_array_equal(data[k],v)
                        samples=data["samples"]
                else:
                    guard=recovery_brake(study.forecast)
                    samples=np.full((len(day),120,4),np.nan)
                    def inspect(t,env,obs,actor,post,base):
                        raw,target=candidates(actor,base)
                        raw_final,_=guard(obs,raw,env)
                        target_final,_=guard(obs,target,env)
                        values=(old.action_to_air(actor),base,old.action_to_air(raw_final),old.action_to_air(target_final))
                        samples[post,t]=np.stack(values,axis=1)[post]
                    trace,record=simulate(study,world,study.dates[stage],codes,"repay",inspect_candidates=inspect)
                    np.testing.assert_array_equal(trace,ref)
                    np.testing.assert_array_equal(record,ledger)
                post=np.isfinite(ledger[...,0])
                assert np.isfinite(samples[post]).all() and np.isnan(samples[~post]).all()
                np.testing.assert_array_equal(samples[...,1][post],ledger[...,1][post])
                up=ledger[...,0]>0
                np.testing.assert_array_equal(samples[...,2][up],ledger[...,2][up])
                same=post & (samples[...,0]==samples[...,1])
                np.testing.assert_array_equal(samples[...,2][same],samples[...,3][same])
                assert samples[post].min()>=0 and samples[post].max()<=AIR_MAX
                if not dest.exists():
                    publish(dest,day=day,member=member,code=codes,samples=samples)
                print(seed,stage,world,int(up.sum()),"risk requests verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    args=p.parse_args()
    run(args.root,args.seed)
