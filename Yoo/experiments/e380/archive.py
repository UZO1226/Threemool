"""Collect paired action costs on the 83 historical dates preceding evaluation."""
import argparse
from collections import defaultdict
import fcntl
import importlib.util
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e369"))
from measurement import features
from timed import pi
from overnight import successor
sys.path.insert(0,str(HERE.parent/"e324"))
spec=importlib.util.spec_from_file_location("frozen_start",HERE.parent/"e324/control.py")
start_policy=importlib.util.module_from_spec(spec)
spec.loader.exec_module(start_policy)
sys.path.insert(0,str(HERE.parent/"e378"))
import directions

PROJECT="e380_action_values"
NAMES=("off","cut","raise","both")
physical=directions.old.scores.physical


def frozen(root,seed,study):
    with np.load(root/"e324_interleaved_starts"/f"s{seed}"/"rules_check.npz") as f:
        rows=f["interleaved"]
        np.testing.assert_array_equal(rows,np.broadcast_to(rows[0],rows.shape))
        np.testing.assert_array_equal(f["day"],study.dates["check"])
        train=f["training_days"]
    grid,fixed,start,high,profile=map(int,rows[0,:5])
    rule=start_policy.Rule(fixed,start,bool(high),profile,tuple(rows[0,5:5+len(start_policy.GRIDS[grid])]))
    plan=start_policy.Plan(grid,rule)
    np.testing.assert_array_equal(plan.encode(),rows[0])
    def codes(days):
        return start_policy.replay([plan]*len(days),start_policy.inputs(study,days))
    check=codes(study.dates["check"])
    for world in pi.WORLDS:
        file=root/"e324_interleaved_starts"/f"s{seed}"/"check"/world/"interleaved.npz"
        with np.load(file) as f:
            np.testing.assert_array_equal(np.repeat(check,5),f["code"])
    assert successor(train[-1])==study.dates["check"][0]
    training_codes=codes(train[:-1])
    return train,dict(zip(train[:-1],training_codes))


def run(root,seed):
    study=pi.HistoricalStudy(seed,root/PROJECT)
    train,code_map=frozen(root,seed,study)
    assert len(train)==84 and set(study.dates["fit"])<=set(code_map)
    assert all(successor(d)<study.dates["check"][0] for d in code_map)
    with (study.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for world in pi.WORLDS:
            source=root/"e326_joint_horizons"/f"s{seed}"/"training"/world
            groups=defaultdict(list)
            for d in code_map:
                with np.load(source/(d+".npz")) as f:
                    assert f["day"].item()==d and f["next_day"].item()==successor(d)
                    groups[tuple(f["batch"])].append(d)
            fit_days,fit_members,fit_codes,fit_arms=directions.load(root,seed,"fit",world)
            for group,requested in groups.items():
                dest=study.out/world
                dest.mkdir(parents=True,exist_ok=True)
                missing=[d for d in requested if not (dest/(d+".npz")).exists()]
                if not missing:
                    continue
                day=np.repeat(group,5)
                member=np.tile(np.arange(5),len(group))
                codes=np.repeat([code_map.get(d,0) for d in group],5)
                following={d:successor(d) if d in code_map else d for d in group}
                assert set(following.values())<=set(train)
                starts=np.where(codes>0,6*((codes-1)//3)+12,120)
                trial=(np.arange(120)[None,:]>=starts[:,None])&(np.arange(120)[None,:]<starts[:,None]+6)
                costs=[]
                for arm in NAMES:
                    if arm=="off":
                        path,_=pi.simulate(study,world,group,np.zeros_like(codes),"both",initial_pulse=False,following=following)
                        neutral=path
                        x=features(neutral,starts)
                    else:
                        path,audit=pi.simulate(study,world,group,codes,arm,initial_pulse=False,
                                              recovery_switch=lambda t,*_:trial[:,t],following=following)
                        before=np.arange(120)<starts[:,None]
                        np.testing.assert_array_equal(path[before],neutral[before])
                        tail=np.arange(120)>=starts[:,None]+6
                        np.testing.assert_array_equal(path[:,:,0][tail],audit[:,:,0][tail])
                    if np.array_equal(day,fit_days):
                        np.testing.assert_array_equal(member,fit_members)
                        same=(codes==fit_codes)|((codes>0)&(fit_codes>0)&((codes-1)//3==((fit_codes-1)//3)))
                        use=np.ones(len(day),bool) if arm=="off" else same
                        np.testing.assert_array_equal(path[use],fit_arms[arm][use])
                    costs.append(np.stack([physical(path,e) for e in (95,120)],axis=1))
                costs=np.stack(costs)
                for d in missing:
                    rows=day==d
                    np.testing.assert_array_equal(member[rows],np.arange(5))
                    with np.load(source/(d+".npz")) as f:
                        np.testing.assert_allclose(costs[0,rows,:,0].T,f["volume"],atol=1e-8,rtol=0)
                    pi.publish(dest/(d+".npz"),day=day[rows],member=member[rows],code=codes[rows],
                               x=x[rows],cost=costs[:,rows],batch=np.array(group))
                print(seed,world,"verified",len(missing),"dates",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    args=p.parse_args()
    run(args.root,args.seed)
