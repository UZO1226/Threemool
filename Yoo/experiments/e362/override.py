"""Limit an ammonia controller's requested flow with an oxygen ceiling."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e361"))
import cascade

PROJECT="e362_oxygen_override"
ARMS=("continuous","approaching")
pi=cascade.pi


def goal(air,nh,prev_nh,oxygen,prev_do,arm):
    primary=pi.pi_target(air,nh,prev_nh)
    ceiling=np.clip(air+8000*(prev_do-oxygen)+3200*(2.-oxygen),0.,pi.AIR_MAX)
    limited=np.minimum(primary,ceiling)
    if arm=="continuous":
        return limited
    assert arm=="approaching"
    return np.where(np.maximum(oxygen,2*oxygen-prev_do)>=2.,limited,primary)


def verify(trace,audit,codes,original,arm):
    assert trace.shape==original.shape==audit.shape==(60,120,3) and np.isfinite(trace).all()
    end=np.where(codes>0,6*((codes-1)//3)+12,120)
    post=np.arange(120)>=end[:,None]
    assert np.isfinite(audit[post]).all() and np.isnan(audit[~post]).all()
    np.testing.assert_array_equal(trace[~post],original[~post])
    for i in np.flatnonzero(codes>0):
        t=end[i]
        prev=trace[i,t-1:-1]
        nh,do=prev[:,1:].astype(np.float32).astype(float).T
        n0,d0=trace[i,t-2:-2,1:].astype(np.float32).astype(float).T
        a=prev[:,0]
        primary=np.clip(a+4000*(nh-n0)+1600*(nh-3.2),0.,pi.AIR_MAX)
        oxygen=np.clip(a-8000*(do-d0)+3200*(2.-do),0.,pi.AIR_MAX)
        restrict=(oxygen<primary) & ((arm=="continuous") | (do>=2.) | (do+(do-d0)>=2.))
        want=np.where(restrict,oxygen,primary)
        base,record,alt=audit[i,t:].T
        np.testing.assert_allclose(want,record,rtol=0,atol=1e-9)
        low=np.maximum(base-pi.LIMIT,np.minimum(base,want))
        high=np.minimum(base+pi.LIMIT,np.maximum(base,want))
        np.testing.assert_array_equal(trace[i,t:,0],np.where((alt>=low)&(alt<=high),alt,base))


def check_primary(root,seed):
    for stage in ("fit","check"):
        for world in pi.WORLDS:
            cell=Path(f"s{seed}")/stage/world
            with np.load(root/pi.PROJECT/cell/"both.npz") as f:
                primary=f["trace"]
                base,want,other=f["audit"].transpose(2,0,1)
                original_bounds=pi.limits(base,want,"both")
                nh=np.roll(primary[:,:,1].astype(np.float32).astype(float),1,axis=1)
                do=np.roll(primary[:,:,2].astype(np.float32).astype(float),1,axis=1)
                air=np.roll(primary[:,:,0],1,axis=1)
            for arm in ARMS:
                on_primary=goal(air,nh,np.roll(nh,1,axis=1),do,np.roll(do,1,axis=1),arm)
                changed=np.isfinite(base) & (pi.limits(base,on_primary,"both")!=original_bounds)
                stop=np.where(changed.any(axis=1),changed.argmax(axis=1),120)
                prefix=np.arange(120)<stop[:,None]
                with np.load(root/PROJECT/cell/(arm+".npz")) as f:
                    np.testing.assert_array_equal(f["trace"][prefix],primary[prefix])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    args=p.parse_args()
    low=np.array([1.,2.1]); before=np.array([1.,2.05]); nh=np.full(2,4.)
    raw=pi.pi_target(np.full(2,4000.),nh,nh)
    proposal=goal(np.full(2,4000.),nh,nh,low,before,"approaching")
    assert proposal[0]==raw[0] and proposal[1]<raw[1]
    cascade.run(args.root,args.seed,project=PROJECT,arms=ARMS,controller=goal,verifier=verify)
    check_primary(args.root,args.seed)
