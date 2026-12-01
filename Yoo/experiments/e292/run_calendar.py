"""Collect the primary rotated dates first, then expand the same experiment to all offsets."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
import pandas as pd

from calendar_dates import (HistoricalStudy, PROJECT, STAGES, WORLDS, archived_fit, fit, model_for,
                            operate, partitions, prepare, publish, simulate)


def run(root,seed,phase,stages):
    study=HistoricalStudy(seed,root/PROJECT)
    train=pd.read_pickle(study.prep/"data.pkl")["days"]["train"]
    groups=partitions(train)
    np.testing.assert_array_equal(groups["weekday_0"],study.dates["fit"])
    assert not set(groups["all_84"]).intersection(study.dates["check"]+study.dates["early"]+study.dates["late"])
    old_model=fit(root,seed)
    with (study.out/".run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if phase=="probe":
            old=archived_fit(root,seed,"raw")
            added=next(day for day in groups["rotated_0"] if day not in study.dates["fit"])
            simulate(study,"raw",[added],old,True)
            print(seed,"new weekly date, archived dates and independent schedule verified",flush=True)
            return
        methods=("weekday_0","rotated_0") if phase=="primary" else tuple(groups)
        training=groups["rotated_0"] if phase=="primary" else groups["all_84"]
        for world in WORLDS:
            prepare(study,world,training,archived_fit(root,seed,world))
        for name in methods:
            model=model_for(study,groups[name],old_model["sd"])
            if name=="weekday_0":
                for key in model:
                    np.testing.assert_array_equal(model[key],old_model[key])
            publish(study.out/f"model_{name}.npz",**model)
            if name in ("weekday_0","rotated_0","all_84"):
                for stage in stages:
                    for world in WORLDS:
                        operate(study,model,name,stage,world)
                    print(seed,stage,name,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    p.add_argument("--phase",choices=("probe","primary","all"),default="all")
    p.add_argument("--stages",nargs="+",choices=STAGES,default=STAGES)
    a=p.parse_args()
    run(a.root,a.seed,a.phase,a.stages)
