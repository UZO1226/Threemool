"""Pair one perturbed command on a deterministic baseline with its opposite at the same process state."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"e272"))
from score_samples import HistoricalStudy, SIGMA, WORLDS, park, publish

BINS = ((0,24),(24,48),(48,72),(72,95))


def branch_draws(seed,n):
    rng=np.random.default_rng(276000+seed)
    times=np.stack([rng.integers(lo,hi,n) for lo,hi in BINS])
    return times,rng.rayleigh(size=times.shape)


def apply_flow(env,flow):
    # The stored physical flow is used before the deviation to preserve the original state precisely.
    t=env.t
    zone=flow[:,None]*env.x["frac"][:,t]
    env.state=env.dyn.step(env.state,env.x["exo"][:,t],zone,env.prev_zone,env.member)
    env.prev_air,env.prev_zone=flow,zone
    env.t=t+1
    return env.obs()


@torch.no_grad()
def rollout(study,world,baseline,times,radii,sign):
    env=study.envs[world]
    obs=env.reset(list(zip(baseline["day"],baseline["member"])))
    guard=park.brake(study.forecast)
    assert guard.bias is guard.do_bias is guard.extra is None
    n,steps=baseline["air"].shape
    next_state=np.empty((n,steps,5))
    supplied=np.empty((n,steps))
    requests=np.empty((n,steps))
    for t in range(steps):
        waiting=t<=times
        np.testing.assert_array_equal(obs[waiting],baseline["observations"][waiting,t])
        previous=(env.x["zone"][:,0] if t==0 else
                  baseline["air"][:,t-1,None]*env.x["frac"][:,t-1])
        np.testing.assert_array_equal(env.prev_zone[waiting],previous[waiting])
        active=np.flatnonzero(t>=times)
        flow=baseline["air"][:,t].copy()
        command=baseline["proposal"][:,t].astype(float)
        if len(active):
            norm=study.agent._t(study.agent.obs_normalizer(obs))
            mu=study.agent.dist(norm).mean.numpy().ravel().astype(float)
            perturb=np.where(times==t,sign*SIGMA*radii,0.)
            commands=np.clip(mu+perturb,-1,1)
            command[active]=commands[active]
            action,_=guard(obs[active],commands[active],park._Rows(env,active))
            flow[active]=park.action_to_air(action)
        obs=apply_flow(env,flow)
        next_state[:,t]=env.state
        supplied[:,t]=flow
        requests[:,t]=command
        if sign==0:
            np.testing.assert_array_equal(command,baseline["proposal"][:,t])
            np.testing.assert_array_equal(flow,baseline["air"][:,t])
            q=np.column_stack([flow*.25,15*(env.state[:,0]>4),15*(env.state[:,2:].max(axis=1)>2)])
            np.testing.assert_array_equal(q,baseline["costs"][:,t])
    return supplied,next_state,requests


def collect(study,source,out,seed,world,index,probe):
    folder=out/f"s{seed}"
    filename=f"{world}_stratum{index}.npz"
    with (folder/f".{world}_{index}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (folder/filename).exists() and not probe:
            return
        with np.load(source/f"s{seed}/{world}_baseline.npz") as f:
            base={k:f[k] for k in ("day","member","observations","air","proposal","costs")}
        draws,radii=branch_draws(seed,len(base["day"]))
        t,rad=draws[index],radii[index]
        if probe:
            rollout(study,world,base,t,rad,0)
            print(seed,world,"all zero-deviation observations, requests, flows and costs verified",flush=True)
            return
        flows,states,commands=map(np.stack,zip(*(rollout(study,world,base,t,rad,s) for s in (1,-1))))
        ids=np.arange(len(t))
        same=flows[0,ids,t]==flows[1,ids,t]
        # Identical interventions yield equal complete paths for these rows.
        np.testing.assert_array_equal(flows[0,same],flows[1,same])
        np.testing.assert_array_equal(states[0,same],states[1,same])
        for k in range(2):
            before=np.arange(flows.shape[2])[None,:]<t[:,None]
            np.testing.assert_array_equal(flows[k][before],base["air"][before])
        publish(folder/filename,day=base["day"],member=base["member"],time=t,radius=rad,
                branch_observation=base["observations"][ids,t],supplied=flows,next_state=states,
                proposal=commands,signs=np.array([1,-1]))
        print(seed,world,index,"branches",len(t),"exactly equal initial flows",same.sum(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    p.add_argument("--world",choices=(*WORLDS,"all"),default="all")
    p.add_argument("--stratum",type=int,choices=range(4))
    p.add_argument("--probe",action="store_true")
    a=p.parse_args()
    study=HistoricalStudy(a.seed,a.out)
    for w in (WORLDS if a.world=="all" else (a.world,)):
        for i in (range(4) if a.stratum is None else (a.stratum,)):
            collect(study,a.source,a.out,a.seed,w,i,a.probe)
