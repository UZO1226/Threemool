"""Allow only positive or only negative bounded NH4 corrections during a six-step trial."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e369"))
from timed import pi

PROJECT = "e377_directional_trial"


def run(root, seed):
    study = pi.HistoricalStudy(seed,root/PROJECT)
    pi.calendar_windows(study,("fit","check"))
    with (study.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for stage in ("fit","check"):
            dates = study.dates[stage]
            for world in pi.WORLDS:
                cell = Path(f"s{seed}")/stage/world
                with np.load(root/"e369_timed_recovery"/cell/"timed.npz") as f:
                    days,members,codes,both,base = (f[k] for k in ("day","member","code","trace","audit"))
                np.testing.assert_array_equal(days,np.repeat(dates,5))
                np.testing.assert_array_equal(members,np.tile(np.arange(5),len(dates)))
                starts = np.where(codes>0,6*((codes-1)//3)+12,120)
                elapsed = np.arange(120)[None,:]-starts[:,None]
                trial = (elapsed>=0)&(elapsed<6)
                signed = np.where(trial,both[:,:,0]-base[:,:,0],0.)
                for arm in ("cut","raise"):
                    dest = root/PROJECT/cell/(arm+".npz")
                    if dest.exists():
                        with np.load(dest) as f:
                            for k,v in (("day",days),("member",members),("code",codes)):
                                np.testing.assert_array_equal(v,f[k])
                            trace,audit=f["trace"],f["audit"]
                    else:
                        trace,audit = pi.simulate(study,world,dates,codes,arm,initial_pulse=False,
                                                  recovery_switch=lambda t,*_: trial[:,t])
                    forbidden = signed>0 if arm=="cut" else signed<0
                    prefix = np.cumsum(forbidden,axis=1)==0
                    np.testing.assert_array_equal(trace[prefix],both[prefix])
                    delta = trace[:,:,0][trial]-audit[:,:,0][trial]
                    bound = pi.limits(audit[:,:,0][trial],audit[:,:,1][trial],arm)-audit[:,:,0][trial]
                    assert np.all((delta==0)|pi.inside(delta,bound))
                    assert (delta<=0).all() if arm=="cut" else (delta>=0).all()
                    after = elapsed>=6
                    np.testing.assert_array_equal(trace[:,:,0][after],audit[:,:,0][after])
                    assert np.isfinite(trace).all()
                    if not dest.exists():
                        dest.parent.mkdir(parents=True,exist_ok=True)
                        pi.publish(dest,day=days,member=members,code=codes,trace=trace,audit=audit)
                    print(seed,stage,world,arm,"verified",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    args=p.parse_args()
    run(args.root,args.seed)
