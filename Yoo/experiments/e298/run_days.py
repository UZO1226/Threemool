"""Operate one precommitted study stage, then verify against the candidate and physical archives."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
import pandas as pd

from plan_days import METHODS, plans
from day_weights import morning_features
from prescribe import HistoricalStudy, STAGES, WORLDS, baseline, check_path, options, physical_run, publish
from profile_results import save_complete, stage_results
from run_common import read_tables
from scenario_inputs import opening_observation

PROJECT = "e298_decision_weights"


def historical_gate(root, project=PROJECT, primary_method="decision_fcsrl"):
    cells = []
    for seed in range(10,15):
        for stage in ("fit","check"):
            path = root/project/f"s{seed}"/f"metrics_{stage}.csv"
            frame = pd.read_csv(path)
            primary = frame[frame.method==primary_method].set_index("world",verify_integrity=True)
            np.testing.assert_array_equal(sorted(primary.index),sorted(WORLDS))
            assert (primary.seed==seed).all() and (primary.stage==stage).all()
            cells.append((seed,primary.strong.all()))
    return sum(all(passed for s,passed in cells if s==seed) for seed in range(10,15))>=4


def run(root, seed, stage, *, project=PROJECT, methods=METHODS, planner=plans):
    if stage in ("early","late") and not historical_gate(root, project, methods[0]):
        raise ValueError("fewer than four seeds passed both registered historical periods")
    study = HistoricalStudy(seed,root/project)
    with (study.out/".run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with np.load(root/"e292_calendar_coverage"/f"s{seed}"/"model_all_84.npz") as archive:
            training = {key:archive[key] for key in ("day","obs","cost","volume")}
        features = morning_features(study.agent,training["obs"])
        dates = np.asarray(study.dates[stage])
        openings = np.stack([opening_observation(study.days[d]) for d in dates])
        query = morning_features(study.agent,openings)
        committed = planner(training,features,dates,query,stage)
        target = study.out/f"plans_{stage}.npz"
        if not target.exists():
            publish(target,**committed)
        with np.load(target) as saved:
            assert set(saved.files)==set(committed)
            for key in committed:
                np.testing.assert_array_equal(committed[key],saved[key])
        for world in WORLDS:
            for method in methods:
                physical_run(study,stage,world,method,None,np.repeat(committed[method],5))

        tables = read_tables(root,seed,stage,False)
        rows = []
        for world,table in zip(WORLDS,tables):
            base = baseline(root,seed,stage,world)
            choices = options(table["delta"])
            for method in methods:
                with np.load(study.out/stage/world/f"{method}.npz") as trace:
                    codes = check_path(trace,table,base,choices)
                    np.testing.assert_array_equal(trace["day"],np.repeat(dates,5))
                    np.testing.assert_array_equal(trace["member"],np.tile(np.arange(5),len(dates)))
                    np.testing.assert_array_equal(trace["initial"],np.repeat(openings,5,axis=0))
                    np.testing.assert_array_equal(trace["code"],codes)
                    np.testing.assert_array_equal(codes,np.repeat(committed[method],5))
            metrics,_ = stage_results(root,seed,stage,world,dict.fromkeys(methods,project))
            rows.extend(metrics)
        frame = pd.DataFrame(rows)
        save_complete(frame,study.out/f"metrics_{stage}.csv")
        return frame


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("stage",choices=STAGES)
    p.add_argument("seed",type=int,choices=range(10,15))
    a=p.parse_args()
    print(run(a.root,a.seed,a.stage).to_string(index=False),flush=True)
