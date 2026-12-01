"""Build a matched twelve-week date design and its one-change training outcomes."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"e291"))
from prescribe import (DailySchedule, HistoricalStudy, STAGES, WORLDS, archived_fit, evaluate, fit,
                       options, park, prescribe, publish)
from run_stopping import check_path, collect, exercise_code

PROJECT="e292_calendar_coverage"
PRIMARY=("rotated_0","weekday_0","all_84")


def partitions(train):
    dates=np.asarray(train,dtype=str)
    assert len(dates)==108
    index=pd.DatetimeIndex(dates[:84])
    pd.testing.assert_index_equal(index,pd.date_range("2021-05-06",periods=84))
    grid=dates[:84].reshape(12,7)
    weeks=np.arange(12)
    groups={}
    for start in range(7):
        groups[f"weekday_{start}"]=grid[:,start]
        groups[f"rotated_{start}"]=grid[weeks,(weeks+start)%7]
    groups["all_84"]=grid.ravel()
    for name in ("weekday","rotated"):
        np.testing.assert_array_equal(np.sort(np.concatenate([groups[f"{name}_{i}"] for i in range(7)])),
                                      groups["all_84"])
    return groups


def date_row(data,day):
    ind=np.flatnonzero(data["day"]==day)
    ind=ind[np.argsort(data["member"][ind])]
    np.testing.assert_array_equal(data["member"][ind],np.arange(5))
    first=data["obs"][0,ind]
    np.testing.assert_array_equal(first,np.repeat(first[:1],5,axis=0))
    return dict(day=np.array(day),obs=first[0],member=data["member"][ind],
                volume=data["volume"][ind],outcomes=options(data["delta"][:,ind]))


def path_for(study,world,day):
    return study.out/"training"/world/f"{day}.npz"


def simulate(study,world,dates,original,probe):
    # Each week must retain its original matrix rows, including the member order within the week.
    base_days=list(study.dates["fit"])
    batch=base_days.copy()
    for day in dates:
        week=(pd.Timestamp(str(day))-pd.Timestamp(str(base_days[0]))).days//7
        assert 0<=week<12 and batch[week]==base_days[week]
        batch[week]=day
    assert batch==sorted(batch) and len(set(batch))==12
    study.dates["calendar_train"]=batch
    episodes=park.choices.old.all_episodes(batch,5)
    env=study.envs[world]
    base=evaluate(study,env,episodes,"neutral",None)
    for week,day in enumerate(batch):
        if day==base_days[week]:
            old=date_row(original,day)
            ix=np.flatnonzero(base["day"]==day)
            np.testing.assert_array_equal(base["member"][ix],old["member"])
            np.testing.assert_allclose(.25*base["air"][ix].sum(axis=1),old["volume"],rtol=0,atol=1e-9)
    new=collect(study,"calendar_train",world,base)
    if probe:
        code=11
        ctl=DailySchedule("world_oracle",None,np.full(len(episodes),code))
        trace=evaluate(study,env,episodes,"world_oracle",None,select_profile=ctl)
        np.testing.assert_array_equal(check_path(trace,new,base,options(new["delta"])),np.full(len(episodes),code))
    for day in batch:
        row=date_row(new,day)
        if day in study.dates["fit"]:
            old=date_row(original,day)
            for key in row:
                if key in ("outcomes","volume"):
                    np.testing.assert_allclose(row[key],old[key],atol=1e-9,rtol=0)
                else:
                    np.testing.assert_array_equal(row[key],old[key])
    # Publish only after all reference days and the optional physical replay have passed.
    if not probe:
        for day in dates:
            dest=path_for(study,world,day)
            dest.parent.mkdir(parents=True,exist_ok=True)
            publish(dest,**date_row(new,day),weekly_batch=np.asarray(batch))


def prepare(study,world,dates,original):
    for day in study.dates["fit"]:
        dest=path_for(study,world,day)
        if not dest.is_file():
            dest.parent.mkdir(parents=True,exist_ok=True)
            publish(dest,**date_row(original,day))
    groups=partitions(pd.read_pickle(study.prep/"data.pkl")["days"]["train"])
    base=groups["weekday_0"]
    rotated=groups["rotated_0"]
    grid=groups["all_84"].reshape(12,7)
    # Fix the context of every additional date even after a partial run or when starting all offsets first.
    batches=[list(rotated)]
    remaining=[[day for day in week if day not in (old,first)]
               for week,old,first in zip(grid,base,rotated)]
    for i in range(max(map(len,remaining))):
        batches.append([week[i] if i<len(week) else old for week,old in zip(remaining,base)])
    required=set(dates)-set(base)
    for batch in batches:
        chunk=[day for day,old in zip(batch,base) if day!=old]
        if not required.intersection(chunk):
            continue
        cached=True
        for day in chunk:
            dest=path_for(study,world,day)
            if not dest.is_file():
                cached=False
                break
            with np.load(dest) as f:
                if "weekly_batch" not in f or not np.array_equal(f["weekly_batch"],batch):
                    cached=False
                    break
        if not cached:
            simulate(study,world,chunk,original,False)
            print(study.seed,world,"additional training dates",len(chunk),chunk[0],chunk[-1],flush=True)


def model_for(study,dates,sd):
    costs,volumes,inputs=[],[],[]
    for w in WORLDS:
        xs,cs,vs=[],[],[]
        for day in dates:
            with np.load(path_for(study,w,day)) as f:
                assert f["day"].item()==day
                if day not in study.dates["fit"]:
                    assert day in f["weekly_batch"]
                np.testing.assert_array_equal(f["member"],np.arange(5))
                xs.append(f["obs"])
                cs.append(f["outcomes"].mean(axis=0))
                vs.append(f["volume"].mean())
        costs.append(cs)
        volumes.append(vs)
        inputs.append(xs)
    np.testing.assert_array_equal(*inputs)
    return dict(day=np.asarray(dates),obs=np.asarray(inputs[0],dtype=float),cost=np.array(costs),
                volume=np.array(volumes),sd=sd.copy())


def operate(study,model,method,stage,world):
    directory=study.out/stage/world
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/f"{method}.npz"
    if not path.is_file():
        chooser=DailySchedule("neighbors_common",model)
        episodes=park.choices.old.all_episodes(study.dates[stage],5)
        trace=evaluate(study,study.envs[world],episodes,method,None,select_profile=chooser)
        np.testing.assert_array_equal(exercise_code(trace["profile"]),chooser.codes)
        publish(path,**trace,code=chooser.codes,initial=chooser.initial)


def verify_against_parent(root,seed,stage,world):
    rel=Path(f"s{seed}")/stage/world
    old=root/"e291_common_schedule"/rel/"neighbors_common.npz"
    with np.load(old) as parent,np.load(root/PROJECT/rel/"weekday_0.npz") as copied:
        assert set(parent.files)==set(copied.files)
        for key in parent:
            np.testing.assert_array_equal(copied[key],parent[key])
