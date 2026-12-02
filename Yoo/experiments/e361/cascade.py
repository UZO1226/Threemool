"""Use an ammonia-dependent oxygen setpoint within the shielded FCSRL recovery."""
import argparse
import fcntl
import importlib.util
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("bounded_pi",HERE.parent/"e358/feedback.py")
pi=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pi)
PROJECT="e361_oxygen_setpoint"
ARMS=("adaptive","fixed")


def goal(air,nh,prev_nh,oxygen,prev_do,arm):
    sp=np.clip(.5*nh,.5,2.) if arm=="adaptive" else 1.6
    before=np.clip(.5*prev_nh,.5,2.) if arm=="adaptive" else 1.6
    error=(sp-oxygen)/2.
    previous_error=(before-prev_do)/2.
    return np.clip(air+16000*(error-previous_error)+6400*error,0.,pi.AIR_MAX)


def probe():
    nh=np.array([2.8,3.3,3.6]); prev=np.array([2.7,3.31,3.8])
    air=np.full_like(nh,4000.)
    np.testing.assert_allclose(goal(air,nh,prev,1.6,1.6,"adaptive"),pi.pi_target(air,nh,prev),atol=1e-9,rtol=0)
    np.testing.assert_allclose(goal(air,nh,prev,1.6,1.6,"fixed"),air)
    assert np.all(goal(air,nh,prev,2.3,1.6,"fixed") < air)


def verify(trace,audit,codes,original,arm):
    assert trace.shape==audit.shape==original.shape==(60,120,3) and np.isfinite(trace).all()
    end=np.where(codes>0,6*((codes-1)//3)+12,120)
    post=np.arange(120)>=end[:,None]
    assert np.isfinite(audit[post]).all() and np.isnan(audit[~post]).all()
    np.testing.assert_array_equal(trace[~post],original[~post])
    last=np.roll(trace,1,axis=1)
    sensors=last[:,:,1:].astype(np.float32).astype(float)
    nh,ox=sensors.transpose(2,0,1)
    target=np.minimum(2.,np.maximum(.5,.5*nh)) if arm=="adaptive" else 1.6
    # Independently expressed in units of oxygen concentration.
    diff=target-ox
    physical=np.clip(last[:,:,0]+8000*(diff-np.roll(diff,1,axis=1))+3200*diff,0.,pi.AIR_MAX)
    base,want,other=audit.transpose(2,0,1)
    np.testing.assert_allclose(want[post],physical[post],rtol=0,atol=1e-9)
    accepted=(other>=np.maximum(base-pi.LIMIT,np.minimum(base,want))) & (other<=np.minimum(base+pi.LIMIT,np.maximum(base,want)))
    np.testing.assert_array_equal(trace[:,:,0][post],np.where(accepted,other,base)[post])
    changed=post & (trace[:,:,0]!=base)
    first=np.where(changed.any(axis=1),changed.argmax(axis=1),120)
    prefix=np.arange(120)<first[:,None]
    np.testing.assert_array_equal(trace[prefix],original[prefix])


def run(root,seed, *, project=PROJECT, arms=ARMS, controller=goal, verifier=verify):
    probe()
    study=pi.HistoricalStudy(seed,root/project)
    pi.calendar_windows(study,("fit","check"))
    with (study.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for stage in ("fit","check"):
            dates=study.dates[stage]
            for world in pi.WORLDS:
                cell=Path(f"s{seed}")/stage/world
                with np.load(root/"e325_overnight"/cell/"interleaved.npz") as f:
                    day,member,codes=(f[k] for k in ("day","member","code"))
                    np.testing.assert_array_equal(day,np.repeat(dates,5))
                    np.testing.assert_array_equal(member,np.tile(np.arange(5),len(dates)))
                    original=np.stack([f[k] for k in pi.KEYS],axis=-1)
                folder=study.out/stage/world
                folder.mkdir(parents=True,exist_ok=True)
                for arm in arms:
                    dest=folder/(arm+".npz")
                    if dest.exists():
                        with np.load(dest) as f:
                            for k,v in (("day",day),("member",member),("code",codes)):
                                np.testing.assert_array_equal(f[k],v)
                            trace,audit=f["trace"],f["audit"]
                    else:
                        def target(*args):
                            return controller(*args,arm)
                        trace,audit=pi.simulate(study,world,dates,codes,"both",oxygen_target=target)
                    verifier(trace,audit,codes,original,arm)
                    if not dest.exists():
                        pi.publish(dest,day=day,member=member,code=codes,trace=trace,audit=audit)
                    print(seed,stage,world,arm,"verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    args=p.parse_args()
    run(args.root,args.seed)
