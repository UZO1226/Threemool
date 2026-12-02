"""Cross the ammonia lead length with the actuator reference for upward proposals."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e350"))
from recovery import HistoricalStudy, KEYS, WORLDS, calendar_windows, publish, signals, simulate, verify

PROJECT="e352_delivered_ammonia_lead"
ARMS={"one_delivered":(1,True),"three_proposal":(3,False),"three_delivered":(3,True)}


def run(root,seed):
    for steps,want in ((1,False),(3,True)):
        risk,falling=signals(np.array([3.75]),np.array([3.65]),np.array([1.8]),steps)
        assert risk.item()==want and not falling.item()
    study=HistoricalStudy(seed,root/PROJECT)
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
                    ref=np.stack([f[k] for k in KEYS],axis=-1)
                folder=study.out/stage/world
                folder.mkdir(parents=True,exist_ok=True)
                for name,(steps,delivered) in ARMS.items():
                    dest=folder/(name+".npz")
                    if dest.exists():
                        with np.load(dest) as f:
                            for k,v in (("day",day),("member",member),("code",codes)):
                                np.testing.assert_array_equal(f[k],v)
                            trace,ledger=f["trace"],f["ledger"]
                    else:
                        trace,ledger=simulate(study,world,dates,codes,"repay",lead_steps=steps,boost_from_delivery=delivered)
                    verify(trace,ledger,codes,ref,"repay",steps)
                    if not dest.exists():
                        publish(dest,day=day,member=member,code=codes,trace=trace,ledger=ledger)
                    print(seed,stage,world,name,"verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    args=p.parse_args()
    run(args.root,args.seed)
