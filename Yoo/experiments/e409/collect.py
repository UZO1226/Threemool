"""Collect the physical continuation costs on the frozen training start schedule."""
import argparse
from collections import defaultdict
import fcntl
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e408"))
import policy as prior
sys.path.insert(0,str(HERE.parent/"e380"))
import archive

PROJECT="e409_frozen_costs"


def simulate(study,world,batch,codes,following,arm):
    start=np.where(codes,6*((codes-1)//3)+12,120)
    def switch(t,obs,log,base,goal,candidate,accepted):
        mode=np.where(t==start,1,np.where(t==start+1,0,arm))
        take=(((mode&1)>0)&(candidate<base))|(((mode&2)>0)&(candidate>base))
        return (t>=start)&(t<start+6)&take
    path,_=prior.model.pi.simulate(study,world,batch,codes,"both",initial_pulse=False,recovery_switch=switch,following=following)
    return path


def physical(path):
    return np.stack([prior.capacity.report.physical(path,end) for end in prior.capacity.ENDS],axis=-2)


def run(root,seed):
    assert prior.selected_front()=="off"
    study=prior.model.pi.HistoricalStudy(seed,root/PROJECT)
    with (study.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for world in prior.model.pi.WORLDS:
            source=root/archive.PROJECT/f"s{seed}"/world
            dest=study.out/world
            dest.mkdir(exist_ok=True)
            groups=defaultdict(list)
            codes_by_day={}
            for f in sorted(source.glob("*.npz")):
                with np.load(f) as old:
                    codes_by_day[f.stem]=int(old["code"][0])
                    if not (dest/f.name).exists():
                        groups[tuple(old["batch"])].append(f.stem)
            assert len(codes_by_day)==83
            fit=prior.load(root,seed,"fit",world,"off")
            for batch,requested in groups.items():
                days=np.repeat(batch,5)
                codes=np.repeat([codes_by_day.get(d,0) for d in batch],5)
                following={d:archive.successor(d) if d in codes_by_day else d for d in batch}
                common=np.array_equal(days,fit.day)
                traces={n:simulate(study,world,batch,codes,following,prior.model.controller.NAMES.index(n))
                        for n in (("cut","off","both") if common else ("cut","both"))}
                x=prior.signals(traces["cut"],codes)
                costs={n:physical(path) for n,path in traces.items()}
                for n,path in traces.items():
                    other=prior.signals(path,codes)
                    for k in x:
                        np.testing.assert_array_equal(x[k],other[k])
                    if common:
                        def start(c):
                            return np.where(c,6*((c-1)//3)+12,120)
                        matched=start(codes)==start(fit.code)
                        np.testing.assert_array_equal(path[matched],fit.paths[prior.model.mag.MENU.index(n),matched])
                for d in requested:
                    mask=days==d
                    loc=Path(f"s{seed}")/world/(d+".npz")
                    with np.load(source/(d+".npz")) as baseline, np.load(root/"e393_probe_costs"/loc) as original, \
                         np.load(root/"e404_training_authority"/loc) as auth:
                        for f in (baseline,original,auth):
                            np.testing.assert_array_equal(f["day"],days[mask])
                            np.testing.assert_array_equal(f["member"],np.arange(5))
                            np.testing.assert_array_equal(f["code"],codes[mask])
                        delta=auth["delta"]
                        old_cost=original["cost"]
                        cost=np.stack([costs["cut"][mask],old_cost[0],costs["both"][mask]])
                        for j,same in ((0,delta>=0),(2,delta==0)):
                            np.testing.assert_array_equal(cost[j,same],old_cost[prior.model.mag.IDS[j],same])
                        if common:
                            np.testing.assert_array_equal(costs["off"][mask],old_cost[0])
                            np.testing.assert_array_equal(physical(fit.neutral[mask]),baseline["cost"][0])
                        prior.model.pi.publish(dest/(d+".npz"),day=days[mask],member=np.arange(5),code=codes[mask],
                                               before=x["before"][mask],response=x["response"][mask],cost=cost,
                                               neutral=baseline["cost"][0])
                print(seed,world,requested[0],len(requested),"verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    args=p.parse_args()
    run(args.root,args.seed)
