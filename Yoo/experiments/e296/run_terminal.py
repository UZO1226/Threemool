"""Commit a common morning schedule and evaluate it on the actual simulated day."""
import argparse
import fcntl
from pathlib import Path

import numpy as np

from branches import HistoricalStudy, PARENT, PROJECT, WORLDS, library, publish, scenario
from terminal_value import METHODS, forecasts
from prescribe import STAGES, objective, physical_run
from profile_results import report
from run_common import read_tables
from run_stopping import baseline, check_path, options
from verify_common import choose
from verify_physical import verify

SOURCES = {m:PARENT if m == "current_start" else PROJECT for m in METHODS}


def plan(root,study,model,donors,day,stage):
    costs = {m:[] for m in METHODS}
    volumes = []
    for w in WORLDS:
        path = scenario(root,study,w,day,stage,donors,model)
        archived = root/PARENT/f"s{study.seed}"/"forecasts"/stage/f"{day}_current_start_{w}.npz"
        key = day if stage == "fit" else "external"
        with np.load(study.out/"models"/w/f"{key}.npz") as fitted, np.load(path) as short, np.load(archived) as full:
            train = fitted["days"]
            np.testing.assert_array_equal(train,model["day"][model["day"]!=day])
            assert stage == "fit" or np.all(train < day)
            assert short["day"].item()==full["day"].item()==day
            for field in ("opening","neighbors"):
                np.testing.assert_array_equal(short[field], full[field])
            predictions = forecasts(study.agent,short["terminal"],short["during"],fitted)
            direct = full["delta"].mean(axis=(0,1))
            volumes.append(full["volume"].mean())
            costs["current_start"].append(direct)
            for method,air in predictions.items():
                choice_costs = direct.copy()
                choice_costs[:,0] = air.mean(axis=0)
                costs[method].append(choice_costs)
    base = np.array(volumes)
    assert (base>0).all()
    result = dict(volume=base,day=np.array(day))
    for method in METHODS:
        cost = np.stack(costs[method])
        assert np.isfinite(cost).all()
        np.testing.assert_array_equal(cost[:,0],0.)
        np.testing.assert_array_equal(cost[:,:,1:],np.stack(costs["current_start"])[:,:,1:])
        code = int(objective(cost[:,None],base[:,None])[0])
        assert code == choose(cost[:,None],base[:,None],[0],False)
        result[method] = code
        result[method+"_cost"] = cost
    with np.load(root/PARENT/f"s{study.seed}"/"forecasts"/stage/f"{day}_choice.npz") as orig:
        assert result["current_start"] == orig["current_start"].item()
        result["opening"] = orig["opening"]
        result["neighbors"] = orig["neighbors"]
    return result


def prepare_plans(root,study,stage,model,donors,available_only=False):
    decisions = []
    folder = study.out/"plans"/stage
    folder.mkdir(exist_ok=True,parents=True)
    for day in study.dates[stage]:
        path = folder/f"{day}.npz"
        if not path.is_file():
            source = root/PARENT/f"s{study.seed}"/"forecasts"/stage/f"{day}_choice.npz"
            if available_only and not source.is_file():
                break
            publish(path,**plan(root,study,model,donors,day,stage))
        with np.load(path) as f:
            assert f["day"].item()==day
            decisions.append(dict(f))
    return decisions


def operate_stage(root,study,stage,model,donors):
    decisions = prepare_plans(root,study,stage,model,donors)
    for world,table in zip(WORLDS,read_tables(root,study.seed,stage,False)):
        neutral = baseline(root,study.seed,stage,world)
        opts = options(table["delta"])
        for method in METHODS:
            codes = np.repeat([d[method].item() for d in decisions],5)
            if method == "current_start":
                path = root/PARENT/f"s{study.seed}"/stage/world/f"{method}.npz"
            else:
                path = physical_run(study,stage,world,method,None,codes)
            with np.load(path) as f:
                np.testing.assert_array_equal(check_path(f,table,neutral,opts),codes)
                np.testing.assert_array_equal(f["day"], np.repeat(study.dates[stage],5))
                np.testing.assert_array_equal(f["initial"],np.repeat([d["opening"] for d in decisions],5,axis=0))
    report(root,[study.seed],[stage],WORLDS,PROJECT,SOURCES)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",nargs="?",type=int,choices=range(10,15))
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--plan-ready",action="store_true",help="Commit available mornings without using target-day outcomes")
    modes.add_argument("--report",action="store_true",help="Aggregate completed physical runs and audit their verdicts")
    p.add_argument("--stages",nargs="+",choices=STAGES,default=STAGES)
    a = p.parse_args()
    if a.report:
        seeds = [a.seed] if a.seed is not None else list(range(10,15))
        report(a.root,seeds,a.stages,WORLDS,PROJECT,SOURCES)
        if tuple(a.stages)==tuple(STAGES):
            verify(a.root,seeds,("e296",))
        raise SystemExit
    if a.seed is None:
        p.error("provide a seed to operate, or use --report")
    study = HistoricalStudy(a.seed,a.root/PROJECT)
    model,donors = library(a.root,study)
    with (study.out/".operation.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for stage in a.stages:
            if a.plan_ready:
                decisions = prepare_plans(a.root,study,stage,model,donors,available_only=True)
                print(a.seed,stage,len(decisions),"morning decisions committed",flush=True)
            else:
                operate_stage(a.root,study,stage,model,donors)
        if not a.plan_ready and tuple(a.stages)==tuple(STAGES):
            report(a.root,[a.seed],STAGES,WORLDS,PROJECT,SOURCES)
            verify(a.root,[a.seed],("e296",))
