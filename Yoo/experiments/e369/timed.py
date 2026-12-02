"""Release the recovery PI after exactly six transitions and retain the physical tail."""
import argparse
import fcntl
import importlib.util
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("bounded_pi",HERE.parent/"e358/feedback.py")
pi=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pi)
PROJECT="e369_timed_recovery"


def run(root,seed):
    study=pi.HistoricalStudy(seed,root/PROJECT)
    pi.calendar_windows(study,("fit","check"))
    with (study.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for stage in ("fit","check"):
            dates=study.dates[stage]
            for world in pi.WORLDS:
                cell=Path(f"s{seed}")/stage/world
                with np.load(root/"e363_recovery_only"/cell/"recovery.npz") as f:
                    day,member,codes,full=(f[k] for k in ("day","member","code","trace"))
                    np.testing.assert_array_equal(day,np.repeat(dates,5))
                    np.testing.assert_array_equal(member,np.tile(np.arange(5),len(dates)))
                start=np.where(codes>0,6*((codes-1)//3)+12,120)
                release=start+6
                path=root/PROJECT/cell/"timed.npz"
                if path.exists():
                    with np.load(path) as f:
                        for k,v in (("day",day),("member",member),("code",codes)):
                            np.testing.assert_array_equal(f[k],v)
                        trace,audit=f["trace"],f["audit"]
                else:
                    def active(t,*_):
                        return (start<=t)&(t<release)
                    trace,audit=pi.simulate(study,world,dates,codes,"both",initial_pulse=False,recovery_switch=active)
                before=np.arange(120)<release[:,None]
                np.testing.assert_array_equal(trace[before],full[before])
                np.testing.assert_array_equal(trace[:,:,0][~before],audit[:,:,0][~before])
                assert np.isfinite(trace).all()
                if not path.exists():
                    path.parent.mkdir(parents=True,exist_ok=True)
                    pi.publish(path,day=day,member=member,code=codes,trace=trace,audit=audit)
                print(seed,stage,world,"verified",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("seed",type=int,choices=range(10,15))
    args=parser.parse_args()
    run(args.root,args.seed)
