"""Check the quota recurrence, fit from historical operation and run the matched controls."""
import argparse
import fcntl
from itertools import permutations
from pathlib import Path

import numpy as np

from allocation import (HistoricalStudy, MODES, PROJECT, STAGES, WORLDS, Schedule, apportion,
                        fit, park, plan, publish, run_schedule)


def toy():
    np.testing.assert_array_equal(apportion(np.array([[0,2],[1,3]])),[1,1,0,0])
    quota=np.array([1,1,0,0])
    samples=np.array([[[.95,.05,0,0],[.05,.95,0,0]],[[.4,.6,0,0],[.4,.6,0,0]]])
    values,_=plan(samples,quota)
    clock,_=plan(samples.mean(axis=1,keepdims=True),quota)
    np.testing.assert_allclose([values[tuple(quota)],clock[tuple(quota)]],[1.45,1.10])
    scores=np.array([[[.4,.6,0,0]],[[.05,.95,0,0]]])
    _,bonus=plan(scores,quota)
    assert (scores[0,0]+bonus[tuple(quota)]).argmax()==0
    assert scores[0,0].argmax()==1


def verify_clock(scores,quota,table):
    mean=scores.mean(axis=1)
    actions=np.repeat(np.arange(len(quota)),quota)
    optimal=max(mean[np.arange(len(actions)),schedule].sum() for schedule in set(permutations(actions)))
    selector=Schedule("clock",quota,scores,None,1,table)
    sequence=[int(selector(np.empty((1,0)),12*k)[0]) for k in range(len(actions))]
    np.testing.assert_allclose(mean[np.arange(len(actions)),sequence].sum(),optimal,rtol=0,atol=1e-12)


def probe(root,study,head,scores,quota,tables):
    toy()
    env=study.envs["raw"]
    episodes=park.choices.old.all_episodes(study.dates["fit"],5)
    forced=np.array([7,0,0,0])
    trace=run_schedule(study,env,episodes,"opportunity",head,scores,forced,plan(scores,forced)[1])
    with np.load(root/"e281_flow_memory"/f"s{study.seed}/fit/raw/baseline.npz") as base:
        for k in ("day","member","air","nh4","max_do"):
            np.testing.assert_array_equal(trace[k],base[k])
    days={day:dict(fields) for day,fields in study.days.items()}
    for day in study.dates["fit"]:
        for key in ("state","exo","frac","air","zone"):
            days[day][key]=days[day][key].copy()
            days[day][key][14:]=0.
    changed=type(env)(days,env.dyn)
    for mode in MODES:
        a=run_schedule(study,env,episodes,mode,head,scores,quota,tables[mode],limit=14)
        b=run_schedule(study,changed,episodes,mode,head,scores,quota,tables[mode],limit=14)
        for k in a:
            np.testing.assert_array_equal(a[k],b[k])
    print("Opportunity costs, exhaustive clock schedule, neutral physical replay and causal decisions verified",flush=True)


def run(root,seed,stages,testing):
    study=HistoricalStudy(seed,root/PROJECT)
    with np.load(root/"e286_paired_profiles"/f"s{seed}/head_soft_raw.npz") as f:
        head=dict(f)
    with (study.out/".run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        scores,quota=fit(root,study,head)
        tables={"opportunity":plan(scores,quota)[1],"clock":plan(scores.mean(axis=1,keepdims=True),quota)[1],"greedy":None}
        verify_clock(scores,quota,tables["clock"])
        print(seed,"quota",quota.tolist(),flush=True)
        if testing:
            probe(root,study,head,scores,quota,tables)
            return
        for stage in stages:
            episodes=park.choices.old.all_episodes(study.dates[stage],5)
            for world in WORLDS:
                dest=study.out/stage/world
                dest.mkdir(parents=True,exist_ok=True)
                for mode in MODES:
                    path=dest/f"{mode}.npz"
                    if not path.is_file():
                        trace=run_schedule(study,study.envs[world],episodes,mode,head,scores,quota,tables[mode])
                        publish(path,**trace,quota=quota)
                    print(seed,stage,world,mode,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    p.add_argument("--stages",nargs="+",choices=STAGES,default=STAGES)
    p.add_argument("--probe",action="store_true")
    a=p.parse_args()
    run(a.root,a.seed,a.stages,a.probe)
