"""Run causal daily schedules before opening held-out counterfactuals, then audit both hindsight controls."""
import argparse
import fcntl
from pathlib import Path
import time

import numpy as np
import pandas as pd

from prescribe import (CAUSAL, MODES, ORACLES, PROJECT, SINGLE, STAGES, WORLDS, HistoricalStudy,
                       archived_fit, baseline, by_date, check_path, fit, objective, options, oracles,
                       physical_run, prescribe, publish)
from shared_bound import shared_bound
from profile_results import report


def read_tables(root,seed,stage,wait):
    if stage=="fit":
        return [archived_fit(root,seed,w) for w in WORLDS]
    paths=[root/SINGLE/f"s{seed}"/stage/w/"single_effects.npz" for w in WORLDS]
    if wait and not all(p.is_file() for p in paths):
        print(seed,stage,"waiting for single-intervention tables",flush=True)
        while not all(p.is_file() for p in paths):
            time.sleep(15)
    parts=[]
    for path in paths:
        with np.load(path) as f:
            parts.append(dict(f))
    return parts


def index_dates(dates,day):
    ind=np.searchsorted(dates,day)
    np.testing.assert_array_equal(dates[ind],day)
    return ind


def hindsight(root,study,stage,model,wait):
    parts=read_tables(root,study.seed,stage,wait)
    data=by_date(parts)
    shared,split=oracles(data)
    use=np.arange(len(shared)) >= max(0,len(shared)-20) if stage in ("early","late") else np.ones(len(shared),bool)
    bound=shared_bound(data["cost"][:,use],data["volume"][:,use])
    for i,(w,part) in enumerate(zip(WORLDS,parts)):
        ind=index_dates(data["day"],part["day"])
        base=baseline(root,study.seed,stage,w)
        candidates=options(part["delta"])
        for mode,codes in zip(ORACLES,(shared,split[i])):
            physical_run(study,stage,w,mode,model,codes[ind])
        for mode in MODES:
            path=study.out/stage/w/f"{mode}.npz"
            with np.load(path) as trace:
                np.testing.assert_array_equal(trace["initial"],part["obs"][0])
                actual=check_path(trace,part,base,candidates)
                daily=(prescribe(model,data["obs"],mode) if mode in CAUSAL
                       else shared if mode=="common_oracle" else split[i])
                np.testing.assert_array_equal(actual,daily[ind])
                np.testing.assert_array_equal(trace["code"],actual)
        selected=data["cost"][i,np.arange(len(shared)),shared]
        independent=data["cost"][i,np.arange(len(shared)),split[i]]
        assert (independent[:,0] >= selected[:,0]-1e-8).all()
    return dict(seed=study.seed,stage=stage,**bound,
                shared_active_days=(shared[use]!=0).sum(),
                different_world_schedules=(split[0,use]!=split[1,use]).sum())


def toy():
    costs=np.zeros((2,1,3,4))
    costs[0,0,:,0]=[0.,6.,-2.]
    costs[1,0,:,0]=[0.,-2.,6.]
    vol=np.full((2,1),100.)
    common,split=oracles(dict(cost=costs,volume=vol))
    np.testing.assert_array_equal(common,[0])
    np.testing.assert_array_equal(split,[[1],[2]])
    bound=shared_bound(costs,vol)
    np.testing.assert_allclose(bound["upper_pct"],2.)
    assert bound["fractional_days"]==1
    costs[:,0,1,0]=3.
    costs[0,0,1,1]=15.
    costs[1,0,1,1]=-15.
    np.testing.assert_array_equal(objective(costs,vol),[0])
    np.testing.assert_array_equal(objective(costs,vol,True),[1])


def run(root,seed,stage_list,phase,wait):
    study=HistoricalStudy(seed,root/PROJECT)
    with (study.out/".run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        model=fit(root,seed)
        assert list(model["day"])==list(study.dates["fit"])
        publish(study.out/"model.npz",**model)
        if phase=="probe":
            toy()
            for w in WORLDS:
                p=physical_run(study,"fit",w,CAUSAL[0],model)
                with np.load(p) as f:
                    np.testing.assert_array_equal(f["code"],prescribe(model,f["initial"],CAUSAL[0]))
            print("Shared and split schedules, fractional bound and coupled physical replay verified",flush=True)
            return
        # Freeze the whole causal evaluation before accessing any held-out branch table.
        for stage in stage_list:
            for mode in CAUSAL:
                paths=[physical_run(study,stage,w,mode,model) for w in WORLDS]
                with np.load(paths[0]) as a,np.load(paths[1]) as b:
                    for key in ("day","member","code","initial"):
                        np.testing.assert_array_equal(a[key],b[key])
                print(seed,stage,mode,flush=True)
        if phase=="causal":
            return
        bounds=[]
        for stage in stage_list:
            bounds.append(hindsight(root,study,stage,model,wait))
            print(seed,stage,"physical paths and bound verified",flush=True)
        path=study.out/("bounds.csv" if tuple(stage_list)==tuple(STAGES) else "bounds_"+"_".join(stage_list)+".csv")
        pd.DataFrame(bounds).to_csv(path.with_suffix(".tmp"),index=False)
        path.with_suffix(".tmp").replace(path)
        report(root,[seed],stage_list,WORLDS,PROJECT,dict.fromkeys(MODES,PROJECT))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    p.add_argument("--stages",nargs="+",choices=STAGES,default=STAGES)
    p.add_argument("--phase",choices=("probe","causal","full"),default="full")
    p.add_argument("--wait",action="store_true")
    args=p.parse_args()
    run(args.root,args.seed,args.stages,args.phase,args.wait)
