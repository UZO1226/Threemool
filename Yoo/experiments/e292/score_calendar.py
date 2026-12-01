"""Measure the paired seven offsets from exhaustive one-intervention trajectories."""
import argparse
import fcntl
from pathlib import Path
import time

import numpy as np
import pandas as pd

from calendar_dates import (PRIMARY, PROJECT, STAGES, WORLDS, check_path, options, prescribe,
                            verify_against_parent)
from run_common import read_tables
from run_stopping import baseline
from profile_results import passed, report, save_complete, verdict
from verify_common import from_sensor


def measured_rows(archive,table,world,stage,seed,models):
    day=table["day"]
    dev=stage in ("early","late")
    dates=np.unique(day)
    if dev:
        dates=dates[-20:]
        start="2021-09-11" if stage=="early" else "2021-10-21"
        np.testing.assert_array_equal(dates,pd.date_range(start,periods=20).strftime("%Y-%m-%d"))
    else:
        assert len(dates)==12
    keep=np.isin(day,dates)
    obs,inverse=np.unique(table["obs"][0],axis=0,return_inverse=True)
    candidates=options(table["delta"])
    rows=[]
    for method,model in models.items():
        codes=prescribe(model,obs,"neighbors_common")
        np.testing.assert_array_equal(codes,[from_sensor(model,x,"neighbors_common") for x in obs])
        codes=codes[inverse]
        z=candidates[np.arange(len(day)),codes][keep].mean(axis=0)
        saving=100*z[0]/table["volume"][keep].mean()
        basic,strong=passed(saving,*z[1:],.5 if dev else 0.)
        rows.append(dict(seed=seed,stage=stage,world=world,method=method,air=-z[0],nh=z[1],do=z[2],
                         mean_nh4=z[3],saving_pct=saving,basic=basic,strong=strong))
        if method in PRIMARY:
            with np.load(archive/PROJECT/f"s{seed}"/stage/world/f"{method}.npz") as trace:
                np.testing.assert_array_equal(trace["initial"],table["obs"][0])
                actual=check_path(trace,table,baseline(archive,seed,stage,world),candidates)
                np.testing.assert_array_equal(actual,codes)
    return rows


def score(root,seed,wait):
    folder=root/PROJECT/f"s{seed}"
    models={}
    names=[f"{kind}_{i}" for kind in ("weekday","rotated") for i in range(7)]+["all_84"]
    for name in names:
        with np.load(folder/f"model_{name}.npz") as f:
            models[name]=dict(f)
    rows=[]
    for stage in STAGES:
        for w,table in zip(WORLDS,read_tables(root,seed,stage,wait)):
            parent=root/"e291_common_schedule"/f"s{seed}"/stage/w/"neighbors_common.npz"
            if wait:
                while not parent.is_file():
                    time.sleep(15)
            # The original Thursday schedule and parent must give exactly the same operational trace.
            verify_against_parent(root,seed,stage,w)
            rows.extend(measured_rows(root,table,w,stage,seed,models))
    m=pd.DataFrame(rows)
    v=verdict(m)
    save_complete(m,folder/"rotation_metrics.csv")
    save_complete(v,folder/"rotation_verdict.csv")
    report(root,[seed],STAGES,WORLDS,PROJECT,dict.fromkeys(PRIMARY,PROJECT))
    a=pd.read_csv(folder/"metrics.csv").set_index(["method","stage","world"]).sort_index()
    b=m[m.method.isin(PRIMARY)].set_index(["method","stage","world"]).sort_index()
    pd.testing.assert_index_equal(a.index,b.index)
    for k in ("air","nh","do","mean_nh4","saving_pct"):
        np.testing.assert_allclose(a[k],b[k],rtol=0,atol=1e-9)
    for k in ("basic","strong"):
        np.testing.assert_array_equal(a[k],b[k])
    print(seed,"all 120 physical cost aggregates checked against the selected schedules",flush=True)


def totals(root):
    folder=root/PROJECT
    seeds=list(range(10,15))
    for name in ("rotation_metrics","rotation_verdict"):
        table=pd.concat([pd.read_csv(folder/f"s{s}"/f"{name}.csv") for s in seeds],ignore_index=True)
        save_complete(table,folder/f"{name}.csv")
    counts=table.groupby("method").admitted_strong.sum()
    pairs=pd.DataFrame([dict(offset=g,rotated=counts[f"rotated_{g}"],weekday=counts[f"weekday_{g}"])
                        for g in range(7)])
    pairs["difference"]=pairs.rotated-pairs.weekday
    save_complete(pairs,folder/"paired_offsets.csv")
    report(root,seeds,STAGES,WORLDS,PROJECT,dict.fromkeys(PRIMARY,PROJECT))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--wait",action="store_true")
    args=p.parse_args()
    seeds=range(10,15) if args.seed is None else [args.seed]
    for seed in seeds:
        lockfile=args.root/PROJECT/f"s{seed}"/".score.lock"
        with lockfile.open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            score(args.root,seed,args.wait)
    if args.seed is None:
        totals(args.root)
