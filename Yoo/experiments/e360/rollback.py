"""Temporarily suppress PI corrections before a fixed first extra DO exceedance."""
import argparse
import fcntl
import importlib.util
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("bounded_pi",HERE.parent/"e358/feedback.py")
pi=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pi)
PROJECT="e360_do_rollback"
LENGTHS={"one":1,"four":4,"twelve":12,"all":120}


def event_time(primary, original, codes):
    event=(primary[:,:,2]>2.) & (original[:,:,2]<=2.)
    start=np.where(codes>0,6*((codes-1)//3)+12,120)
    assert not (event & (np.arange(120)<start[:,None])).any()
    return np.where(event.any(axis=1),event.argmax(axis=1),-1),start


def run(root,seed):
    study=pi.HistoricalStudy(seed,root/PROJECT)
    pi.calendar_windows(study,("fit","check"))
    with (study.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for stage in ("fit","check"):
            dates=study.dates[stage]
            for world in pi.WORLDS:
                cell=Path(f"s{seed}")/stage/world
                with np.load(root/pi.PROJECT/cell/"both.npz") as f, np.load(root/"e325_overnight"/cell/"interleaved.npz") as o:
                    day,member,codes=(f[k] for k in ("day","member","code"))
                    for k in ("day","member","code"):
                        np.testing.assert_array_equal(f[k],o[k])
                    np.testing.assert_array_equal(day,np.repeat(dates,5))
                    np.testing.assert_array_equal(member,np.tile(np.arange(5),len(dates)))
                    primary,logged=f["trace"],f["audit"]
                    original=np.stack([o[k] for k in pi.KEYS],axis=-1)
                event,start=event_time(primary,original,codes)
                t=np.arange(120)
                eligible=np.isfinite(logged[:,:,0]) & (primary[:,:,0]!=logged[:,:,0])
                folder=study.out/stage/world
                folder.mkdir(parents=True,exist_ok=True)
                for name,length in LENGTHS.items():
                    begin=np.maximum(start,event-length+1)
                    mute=(t>=begin[:,None]) & (t<=event[:,None])
                    first_changed=mute & eligible
                    first=np.where(first_changed.any(axis=1),first_changed.argmax(axis=1),120)
                    dest=folder/(name+".npz")
                    if dest.exists():
                        with np.load(dest) as f:
                            for k,v in (("day",day),("member",member),("code",codes),("event",event),("begin",begin)):
                                np.testing.assert_array_equal(f[k],v)
                            trace,audit=f["trace"],f["audit"]
                    elif first_changed.any():
                        def choose(step,env,obs,base,candidate,proposed):
                            return proposed & ~mute[:,step]
                        trace,audit=pi.simulate(study,world,dates,codes,"both",check_candidate=choose)
                    else:
                        trace,audit=primary,logged
                    common=t<first[:,None]
                    np.testing.assert_array_equal(trace[common],primary[common])
                    np.testing.assert_array_equal(audit[common],logged[common])
                    np.testing.assert_array_equal(trace[:,:,0][mute],audit[:,:,0][mute])
                    i=np.flatnonzero(first<120)
                    np.testing.assert_array_equal(trace[i,first[i],0],logged[i,first[i],0])
                    base,goal,other=audit.transpose(2,0,1)
                    post=t>=start[:,None]
                    choose=(~mute) & pi.inside(other-base,pi.limits(base,goal,"both")-base)
                    np.testing.assert_array_equal(trace[:,:,0][post],np.where(choose,other,base)[post])
                    if name=="all":
                        until=t<=event[:,None]
                        np.testing.assert_array_equal(trace[until],original[until])
                    if not dest.exists():
                        pi.publish(dest,day=day,member=member,code=codes,event=event,begin=begin,trace=trace,audit=audit)
                    print(seed,stage,world,name,"verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    args=p.parse_args()
    run(args.root,args.seed)
