"""Pick one precommitted schedule using complete historical dates as the neighbors."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"e290"))
from stopping import (HistoricalStudy, PROJECT as SINGLE, STARTS, STAGES, WORLDS, archived_fit,
                      evaluate, options, park, publish)
from run_stopping import baseline, check_path, exercise_code

PROJECT = "e291_common_schedule"
CAUSAL = ("neighbors_common", "neighbors_average", "uniform_common")
ORACLES = ("common_oracle", "world_oracle")
MODES = CAUSAL + ORACLES
LIMIT = np.array([0.,0.,.05])


def by_date(parts):
    observations, effects, volumes = [], [], []
    dates = np.unique(parts[0]["day"])
    for p in parts:
        order = np.lexsort((p["member"],p["day"])).reshape(-1,5)
        np.testing.assert_array_equal(p["day"][order],np.repeat(dates[:,None],5,axis=1))
        np.testing.assert_array_equal(p["member"][order],np.tile(np.arange(5),(len(dates),1)))
        x = p["obs"][0,order]
        np.testing.assert_array_equal(x,np.repeat(x[:,:1],5,axis=1))
        observations.append(x[:,0])
        effects.append(options(p["delta"])[order].mean(axis=1))
        volumes.append(p["volume"][order].mean(axis=1))
    np.testing.assert_array_equal(*observations)
    return dict(day=dates,obs=observations[0].astype(float),cost=np.stack(effects),volume=np.stack(volumes))


def fit(root, seed):
    data = by_date([archived_fit(root,seed,w) for w in WORLDS])
    assert data["obs"].shape == (12,11)
    sd = data["obs"].std(axis=0)
    sd[np.ptp(data["obs"],axis=0)==0] = 1.
    data["sd"] = sd
    return data


def objective(cost,volume,pooled=False):
    # world, query date, candidate, physical measure
    pct = np.divide(100*cost[...,0],volume[:,:,None],
                    out=np.zeros_like(cost[...,0]),where=volume[:,:,None]>0)
    if pooled:
        gain = pct.mean(axis=0)
        feasible = (cost[...,1:].mean(axis=0)<=LIMIT).all(axis=-1)
    else:
        gain = pct.min(axis=0)
        feasible = (cost[...,1:]<=LIMIT).all(axis=(0,3))
    scores = np.where(feasible & (gain>0),gain,-np.inf)
    scores[:,0] = 0.
    return scores.argmax(axis=1)


def prescribe(model, obs, method):
    assert method in CAUSAL
    n = len(model["day"])
    if method == "uniform_common":
        indices = np.broadcast_to(np.arange(n),(len(obs),n))
    else:
        dx = (obs[:,None].astype(float)-model["obs"][None])/model["sd"]
        distances = np.einsum("qdf,qdf->qd",dx,dx)
        indices = np.argsort(distances,axis=1,kind="stable")[:,:4]
    costs = model["cost"][:,indices].mean(axis=2)
    volumes = model["volume"][:,indices].mean(axis=2)
    return objective(costs,volumes,method=="neighbors_average")


def oracles(data):
    costs,volumes=data["cost"],data["volume"]
    shared=objective(costs,volumes)
    split=np.stack([objective(c[None],v[None]) for c,v in zip(costs,volumes)])
    return shared,split


class DailySchedule:
    def __init__(self, method, model, codes=None):
        self.method,self.model,self.assigned = method,model,codes
        self.codes = None
        self.initial = None

    def __call__(self,obs,step):
        if step == 0:
            self.initial = obs.copy()
            self.codes = (prescribe(self.model,obs,self.method) if self.method in CAUSAL
                          else np.asarray(self.assigned,dtype=int).copy())
            assert self.codes.shape == (len(obs),)
        slot = STARTS.index(step)
        code = self.codes
        return np.where((code>0) & ((code-1)//3==slot),(code-1)%3+1,0)


def physical_run(study,stage,world,method,model,codes=None):
    cell = study.out/stage/world
    cell.mkdir(parents=True,exist_ok=True)
    path=cell/f"{method}.npz"
    if not path.is_file():
        selector=DailySchedule(method,model,codes)
        episodes=park.choices.old.all_episodes(study.dates[stage],5)
        trace=evaluate(study,study.envs[world],episodes,method,None,select_profile=selector)
        np.testing.assert_array_equal(exercise_code(trace["profile"]),selector.codes)
        publish(path,**trace,initial=selector.initial,code=selector.codes)
    return path
