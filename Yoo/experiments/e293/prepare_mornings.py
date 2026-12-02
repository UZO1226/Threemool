"""Compute independent mornings in their original four-donor batch for the standard stage runner."""
import argparse
import fcntl
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from run_scenarios import HistoricalStudy, METHODS, PROJECT, SIMULATED, WORLDS, library, plan_one
from scenario_inputs import nearest_dates, opening_observation


def inputs(study, model, day):
    opening = opening_observation(study.days[day])
    neighbors = nearest_dates(day, opening, model["day"], model["obs"], model["sd"])
    assert (neighbors < day).all()
    return opening, neighbors


def compare_file(first, second):
    with np.load(first) as a, np.load(second) as b:
        assert set(a.files) == set(b.files)
        for k in a.files:
            if k == "seconds":
                assert a[k].item() > 0 and b[k].item() > 0
            else:
                np.testing.assert_array_equal(a[k], b[k])


def canonical_near(folder, dates, index):
    # Only the stage runner writes a choice file. Leave its current and next day to it.
    first = next((i for i,d in enumerate(dates) if not (folder/f"{d}_choice.npz").exists()), len(dates))
    return index <= first+1


def prepare(study, model, donors, stage, replay):
    dates = list(study.dates[stage])
    folder = study.out / "forecasts" / stage
    folder.mkdir(parents=True, exist_ok=True)
    planning = SimpleNamespace(agent=study.agent, forecast=study.forecast, plants=study.plants,
                               env_type=type(study.envs[WORLDS[0]]))
    sequence = [dates.index(replay)] if replay else reversed(range(len(dates)))
    for index in sequence:
        day = dates[index]
        names = [f"{day}_{m}_timing.npz" for m in SIMULATED]
        names += [f"{day}_{m}_{world}.npz" for m in SIMULATED for world in WORLDS]
        if not replay and (canonical_near(folder,dates,index) or any((folder/n).exists() for n in names)):
            continue
        opening, neighbors = inputs(study, model, day)
        with TemporaryDirectory(dir=folder,prefix=".morning-") as tmp:
            local = Path(tmp)
            plan = plan_one(planning,model,donors,day,opening,neighbors,local,study.seed)
            assert all((local/n).is_file() for n in names)
            if replay:
                for n in names:
                    compare_file(local/n,folder/n)
                with np.load(folder/f"{day}_choice.npz") as stored:
                    np.testing.assert_array_equal(stored["opening"],opening)
                    np.testing.assert_array_equal(stored["neighbors"],neighbors)
                    for k,v in plan.items():
                        np.testing.assert_array_equal(stored[k],v)
                print(study.seed,stage,day,"four forecasts, both timing decisions, and three choices reproduced",flush=True)
                continue
            if canonical_near(folder,dates,index) or any((folder/n).exists() for n in names):
                continue
            # Each link exposes a completed archive without replacing a stage runner's work.
            for n in names:
                try:
                    os.link(local/n,folder/n)
                except FileExistsError:
                    compare_file(local/n,folder/n)
            print(study.seed,stage,day,"prepared",*[int(plan[m]) for m in METHODS],flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    p.add_argument("--stages",nargs="+",choices=("early","late"),default=("early","late"))
    p.add_argument("--replay",help="Reproduce an already completed date in a single requested stage")
    a=p.parse_args()
    if a.replay and len(a.stages)!=1:
        p.error("specify one stage for replay")
    study=HistoricalStudy(a.seed,a.root/PROJECT)
    model,donors=library(a.root,study)
    with (study.out/".prefetch_mornings.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for stage in a.stages:
            prepare(study,model,donors,stage,a.replay)
