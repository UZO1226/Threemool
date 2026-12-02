"""Measure matched day and overnight costs for all single-pulse actions on eligible training dates."""
import argparse
from collections import defaultdict
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(EXP/"e325"))
from overnight import coast, simulate_control, successor
from grid_data import STEPS, HistoricalStudy, WORLDS, physical_step, publish, recovery_brake
from profiles import PROFILES, copy_env, park
from day_costs import costs

PROJECT = "e326_joint_horizons"
COLUMNS = np.arange(1,43).reshape(14,3)


def scaled_delta(delta, horizon):
    result=delta.copy()
    result[...,0]*=-1
    result[...,3]/=horizon
    return result


@torch.no_grad()
def counterfactuals(study,world,batch,following, *, starts=STEPS):
    neutral=lambda slot,sensors: np.zeros(len(sensors),int)
    base=simulate_control(study,world,batch,neutral,following=following)
    measured=np.stack([base[k] for k in ("air","nh4","max_do")],axis=2)
    env=study.envs[world]
    env.reset(park.choices.old.all_episodes(batch,5))
    n=len(env.member)
    unit=np.full(n,1000)
    guard=recovery_brake(study.forecast)
    effects=np.full((2,n,43,4),np.nan)
    effects[:,:,0]=0.
    tail_ref=costs(measured[:,95:])
    for step in range(95):
        if step in starts:
            remaining=costs(measured[:,step:95])
            for profile in (1,2,3):
                other=copy_env(env)
                sibling_guard=recovery_brake(study.forecast)
                suffix=[]
                for t in range(step,95):
                    offset=t-step
                    scale=np.full(n,PROFILES[profile,offset//6]) if offset<12 else unit
                    suffix.append(physical_step(study,other,sibling_guard,scale))
                day_delta=costs(np.stack(suffix,axis=1))-remaining
                runout=coast(study,other,sibling_guard,following=following)
                total_delta=day_delta+(costs(runout)-tail_ref)
                code=3*(step//6)+profile
                effects[0,:,code]=scaled_delta(day_delta,95)
                effects[1,:,code]=scaled_delta(total_delta,120)
        original=physical_step(study,env,guard,unit)
        np.testing.assert_array_equal(original,measured[:,step])
    volume=np.stack([costs(measured[:,:h])[:,0] for h in (95,120)])
    return base,effects,volume


def allowed_days(root,seed):
    parent=root/"e292_calendar_coverage"/f"s{seed}"
    with np.load(parent/"model_all_84.npz") as f:
        dates=f["day"]
    assert len(dates)==84
    assert all(successor(d)==n for d,n in zip(dates[:-1],dates[1:],strict=True))
    return parent,dates


def prepare(root,seed):
    study=HistoricalStudy(seed,root/PROJECT)
    parent,dates=allowed_days(root,seed)
    assert successor(dates[-1])==study.dates["check"][0]
    with (study.out/".train.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for world in WORLDS:
            dest=study.out/"training"/world
            dest.mkdir(parents=True,exist_ok=True)
            batches=defaultdict(list)
            for d in dates[:-1]:
                with np.load(parent/"training"/world/f"{d}.npz") as f:
                    batch=tuple(f["weekly_batch"]) if "weekly_batch" in f else tuple(study.dates["fit"])
                assert d in batch and set(batch)<=set(dates)
                batches[batch].append(d)
            for batch,requested in batches.items():
                missing=[]
                for d in requested:
                    path=dest/f"{d}.npz"
                    if path.exists():
                        with np.load(path) as f:
                            assert f["day"].item()==d and f["next_day"].item()==successor(d)
                            np.testing.assert_array_equal(f["batch"],batch)
                            assert f["cost"].shape==(2,5,43,4) and np.isfinite(f["cost"]).all()
                    else:
                        missing.append(d)
                if not missing:
                    continue
                following={d:(d if d==dates[-1] else successor(d)) for d in batch}
                assert set(following.values())<=set(dates)
                base,effects,volume=counterfactuals(study,world,batch,following)
                assert np.isfinite(effects).all()
                for d in missing:
                    idx=np.flatnonzero(base["day"]==d)
                    np.testing.assert_array_equal(base["member"][idx],np.arange(5))
                    assert following[d]==successor(d)
                    for parity,source in enumerate(("e292_calendar_coverage","e324_interleaved_starts")):
                        with np.load(root/source/f"s{seed}"/"training"/world/f"{d}.npz") as old:
                            target=effects[0,idx][:,COLUMNS[parity::2].ravel()]
                            np.testing.assert_allclose(target,old["outcomes"][:,1:],rtol=0,atol=1e-9)
                            np.testing.assert_allclose(volume[0,idx],old["volume"],rtol=0,atol=1e-9)
                for d in missing:
                    idx=np.flatnonzero(base["day"]==d)
                    publish(dest/f"{d}.npz",day=np.array(d),next_day=np.array(following[d]),
                            batch=np.asarray(batch),member=base["member"][idx],
                            cost=effects[:,idx],volume=volume[:,idx])
                print(seed,world,"verified",len(missing),"dates at both horizons",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,required=True,choices=range(10,15))
    args=p.parse_args()
    prepare(args.root,args.seed)
