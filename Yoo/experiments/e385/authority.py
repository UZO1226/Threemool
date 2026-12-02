"""Retrieve prospective guarded recovery authority on the exact historical training batches."""
import argparse
from collections import defaultdict
import fcntl
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e380"))
import archive

pi=archive.pi
PROJECT="e385_start_authority"


def observed(codes,audit):
    rows=np.flatnonzero(codes)
    result=np.zeros((len(codes),3))
    t=6*((codes[rows]-1)//3)+12
    base,goal,candidate=audit[rows,t].T
    delta=candidate-base
    executable=np.where(pi.inside(delta,np.clip(goal-base,-pi.LIMIT,pi.LIMIT)),delta,0.)
    result[rows]=np.column_stack((base,goal-base,executable))
    assert np.isfinite(result).all() and (np.abs(executable)<=pi.LIMIT).all()
    return result


def run(root,seed):
    study=pi.HistoricalStudy(seed,root/PROJECT)
    source=root/"e380_action_values"/f"s{seed}"
    dates,code_map=archive.frozen(root,seed,study)
    with (study.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for world in pi.WORLDS:
            batches=defaultdict(list)
            for d in code_map:
                with np.load(source/world/(d+".npz")) as f:
                    batches[tuple(f["batch"])].append(d)
            folder=study.out/world
            folder.mkdir(parents=True,exist_ok=True)
            for batch,requested in batches.items():
                missing=[d for d in requested if not (folder/(d+".npz")).exists()]
                if not missing:
                    continue
                day=np.repeat(batch,5)
                codes=np.repeat([code_map.get(d,0) for d in batch],5)
                neutral=np.zeros(len(day),bool)
                following={d:archive.successor(d) if d in code_map else d for d in batch}
                assert set(following.values())<=set(dates)
                trace,audit=pi.simulate(study,world,batch,codes,"both",initial_pulse=False,
                                        recovery_switch=lambda *_:neutral,following=following)
                active=np.arange(120)[None,:]>=np.where(codes,6*((codes-1)//3)+12,120)[:,None]
                np.testing.assert_array_equal(trace[:,:,0][active],audit[:,:,0][active])
                extra=observed(codes,audit)
                costs=np.stack([archive.physical(trace,e) for e in (95,120)],axis=1)
                for d in missing:
                    mask=day==d
                    with np.load(source/world/(d+".npz")) as f:
                        np.testing.assert_array_equal(codes[mask],f["code"])
                        np.testing.assert_array_equal(costs[mask],f["cost"][0])
                    pi.publish(folder/(d+".npz"),day=day[mask],member=np.arange(5),code=codes[mask],authority=extra[mask])
                print(seed,world,"verified",len(missing),"dates",flush=True)
            with np.load(root/"e369_timed_recovery"/f"s{seed}"/"check"/world/"timed.npz") as f:
                d,m,c,audit,tr=(f[key] for key in ("day","member","code","audit","trace"))
            extra=observed(c,audit)
            rows=np.flatnonzero(c)
            start=6*((c[rows]-1)//3)+12
            np.testing.assert_allclose(extra[rows,0]+extra[rows,2],tr[rows,start,0],atol=1e-9,rtol=0)
            pi.publish(study.out/("check_"+world+".npz"),day=d,member=m,code=c,authority=extra)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    args=p.parse_args()
    run(args.root,args.seed)
