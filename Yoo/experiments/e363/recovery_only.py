"""Apply archived NH4 PI at its original start time after a neutral prefix."""
import argparse
import fcntl
import importlib.util
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("bounded_ammonia_pi",HERE.parent/"e358/feedback.py")
pi=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pi)

PROJECT="e363_recovery_only"


def run(root,seed):
    study=pi.HistoricalStudy(seed,root/PROJECT)
    pi.calendar_windows(study,("fit","check"))
    with (study.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for stage in ("fit","check"):
            dates=study.dates[stage]
            for world in pi.WORLDS:
                cell=Path(f"s{seed}")/stage/world
                folder=root/"e325_overnight"/cell
                with np.load(folder/"interleaved.npz") as pulse, np.load(folder/"neutral.npz") as neutral:
                    day,member,codes=(pulse[k] for k in ("day","member","code"))
                    for k,val in (("day",day),("member",member)):
                        np.testing.assert_array_equal(val,neutral[k])
                    np.testing.assert_array_equal(day,np.repeat(dates,5))
                    np.testing.assert_array_equal(member,np.tile(np.arange(5),len(dates)))
                    untreated=np.stack([neutral[k] for k in pi.KEYS],axis=-1)
                    pulsed=np.stack([pulse[k] for k in pi.KEYS],axis=-1)
                end=np.where(codes>0,6*((codes-1)//3)+12,120)
                before=np.arange(120)<end[:,None]
                with np.load(root/pi.PROJECT/cell/"both.npz") as combined:
                    np.testing.assert_array_equal(combined["trace"][before],pulsed[before])
                dest=root/PROJECT/cell/"recovery.npz"
                dest.parent.mkdir(parents=True,exist_ok=True)
                if dest.exists():
                    with np.load(dest) as f:
                        for k,val in (("day",day),("member",member),("code",codes)):
                            np.testing.assert_array_equal(f[k],val)
                        trace,audit=f["trace"],f["audit"]
                else:
                    trace,audit=pi.simulate(study,world,dates,codes,"both",initial_pulse=False)
                pi.verify(trace,audit,codes,untreated,"both")
                if not dest.exists():
                    pi.publish(dest,day=day,member=member,code=codes,trace=trace,audit=audit)
                print(seed,stage,world,"verified",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("seed",type=int,choices=range(10,15))
    args=parser.parse_args()
    run(args.root,args.seed)
