"""Collect exhaustive single-change outcomes, run the four policies, and check their physical paths."""
import argparse
import fcntl
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from envelope import envelope
from stopping import (HistoricalStudy, MODES, PROJECT, STARTS, STAGES, WORLDS, Selector, after_greedy,
                      archived_fit, best, branch_traces, costs, effect, evaluate, learn, options, park,
                      physical_step, publish, recovery_brake)


def baseline(root, seed, stage, world):
    with np.load(root/"e281_flow_memory"/f"s{seed}"/stage/world/"baseline.npz") as base:
        return dict(base)


def as_trace(archive):
    return np.stack([archive[k] for k in ("air","nh4","max_do")],axis=2)


@torch.no_grad()
def collect(study, stage, world, base, starts=STARTS):
    episodes = park.choices.old.all_episodes(study.dates[stage],5)
    env = study.envs[world]
    env.reset(episodes)
    day = np.array([d for d,_ in episodes])
    np.testing.assert_array_equal(day,base["day"])
    np.testing.assert_array_equal(env.member,base["member"])
    reference = as_trace(base)
    obs, totals = [], []
    guard = recovery_brake(study.forecast)
    for t in range(env.T):
        if t in starts:
            obs.append(env.obs().copy())
            values = []
            for j,trace in enumerate(branch_traces(study,env,t)):
                if j == 0:
                    np.testing.assert_array_equal(trace,reference[:,t:])
                values.append(costs(trace))
            totals.append(np.stack(values,axis=1))
        real = physical_step(study,env,guard,np.full(len(day),1000))
        np.testing.assert_array_equal(real,reference[:,t])
    return dict(day=day,member=base["member"],obs=np.stack(obs),delta=effect(np.stack(totals)),
                volume=costs(reference)[:,0])


def exercise_code(ids):
    used = ids != 0
    assert (used.sum(axis=1) <= 1).all()
    return np.where(used,3*np.arange(7)[None]+ids,0).sum(axis=1)


def check_path(trace, data, base, choices):
    for key in ("day","member"):
        np.testing.assert_array_equal(trace[key],data[key])
        np.testing.assert_array_equal(trace[key],base[key])
    actual = costs(as_trace(trace)) - costs(as_trace(base))
    actual[:,0] *= -1
    actual[:,3] /= 95.
    code = exercise_code(trace["profile"])
    expected = choices[np.arange(len(actual)),code]
    np.testing.assert_allclose(actual,expected,atol=1e-9,rtol=0)
    return code


def save_rollout(study,stage,world,mode,model,oracle=None):
    dest = study.out/stage/world
    dest.mkdir(parents=True,exist_ok=True)
    path = dest/f"{mode}.npz"
    if not path.is_file():
        episodes = park.choices.old.all_episodes(study.dates[stage],5)
        control = Selector(mode,model,len(episodes),oracle)
        trace = evaluate(study,study.envs[world],episodes,mode,None,select_profile=control)
        exercise_code(trace["profile"])
        publish(path,**trace)
    return path


def run_cell(study, stage, world, model, data, base):
    candidates = options(data["delta"])
    oracle = best(candidates[:,1:])
    save_rollout(study,stage,world,"clairvoyant",model,oracle)
    for mode in MODES:
        path = study.out/stage/world/f"{mode}.npz"
        with np.load(path) as source:
            trace = dict(source)
        code = check_path(trace,data,base,candidates)
        control = Selector(mode,model,len(data["day"]),oracle if mode=="clairvoyant" else None)
        from_neutral = np.stack([control(obs,t) for obs,t in zip(data["obs"],STARTS)],axis=1)
        np.testing.assert_array_equal(from_neutral,trace["profile"])
        if mode == "clairvoyant":
            np.testing.assert_array_equal(code,oracle)
        print(study.seed,stage,world,mode,flush=True)
    include = np.isin(data["day"], np.unique(data["day"])[-20:]) if stage in ("early","late") else np.ones(len(data["day"]),bool)
    bounds = envelope(candidates[include],data["volume"][include])
    return dict(seed=study.seed,stage=stage,world=world,**bounds)


def toy():
    x = np.zeros((7,1,11))
    now = np.zeros((7,12,12))
    now[0,-1,0] = 1.
    now[1,-1,4] = 4.
    wait = np.zeros((7,12,4))
    wait[0,-1,0] = 2.
    h = dict(mu=np.zeros((7,11)),sd=np.ones((7,11)),now=now,wait=wait,fixed=0)
    for mode, code in (("greedy",1),("wait_value",5),("fixed",0)):
        selector = Selector(mode,h,1)
        actions = np.stack([selector(xt,t) for xt,t in zip(x,STARTS)],axis=1)
        np.testing.assert_array_equal(exercise_code(actions),[code])
    y = np.zeros((7,1,3,4))
    y[1,0,1] = [4.,-15.,0.,.01]
    y[-1,0,2] = [3.,0.,0.,0.]
    ids = np.array([[0,2,0,0,0,0,3]]).T
    delayed = after_greedy(y,ids)
    np.testing.assert_array_equal(delayed[0,0], y[1,0,1])
    np.testing.assert_array_equal(delayed[1:6,0],np.tile(y[-1,0,2],(5,1)))
    assert not delayed[-1].any()
    c = np.zeros((2,2,4))
    c[:,1] = [[10.,2.,0.,0.],[1.,-1.,0.,0.]]
    b = envelope(c,np.array([50.,50.]))
    integer = max(sum(c[i,j,0] for i,j in enumerate(permutation)) for permutation in product(range(2),repeat=2)
                  if sum(c[i,j,1] for i,j in enumerate(permutation)) <= 0)
    np.testing.assert_allclose([integer,b["pathwise_pct"],b["aggregate_upper_pct"],b["air_only_upper_pct"]],
                               [1.,1.,6.,11.])
    assert b["fractional_paths"] == 1


def run(root, seed, probe, stages):
    study = HistoricalStudy(seed,root/PROJECT)
    with (study.out/".run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        fit = {w:archived_fit(root,seed,w) for w in WORLDS}
        for w in WORLDS:
            assert set(fit[w]["day"]) == set(study.dates["fit"])
        model = learn(list(fit.values()))
        publish(study.out/"model.npz",**model)
        if probe:
            toy()
            world = "raw"
            base = baseline(root,seed,"fit",world)
            new = collect(study,"fit",world,base,(12,))
            np.testing.assert_array_equal(new["obs"],fit[world]["obs"][1:2])
            np.testing.assert_allclose(new["delta"],fit[world]["delta"][1:2],rtol=0,atol=1e-9)
            print("Four suffixes across 60 historical paths, stopping and certified bounds verified",flush=True)
            return
        rows = []
        for stage in stages:
            for w in WORLDS:
                base = baseline(root,seed,stage,w)
                dest = study.out/stage/w
                dest.mkdir(parents=True,exist_ok=True)
                for mode in ("wait_value","greedy","fixed"):
                    save_rollout(study,stage,w,mode,model)
                table = dest/"single_effects.npz"
                if stage == "fit":
                    data = fit[w]
                else:
                    if not table.is_file():
                        publish(table,**collect(study,stage,w,base))
                    with np.load(table) as f:
                        data = dict(f)
                rows.append(run_cell(study,stage,w,model,data,base))
        if tuple(stages) == tuple(STAGES):
            path = study.out/"bounds.csv"
            pd.DataFrame(rows).to_csv(path.with_suffix(".tmp"),index=False)
            path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    p.add_argument("--probe",action="store_true")
    p.add_argument("--stages",nargs="+",choices=STAGES,default=STAGES)
    args = p.parse_args()
    run(args.root,args.seed,args.probe,args.stages)
