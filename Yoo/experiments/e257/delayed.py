"""Replay a common 4h prefix and then run the lower-scale actor on its own state."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"e193"))
import simulate as park

ROOT=Path("/home/jio/fcsrl_src/results")
SWITCH=16


def simulate(out,prefix,seed,world,limit=95):
    torch.set_num_threads(1)
    choices=park.choices
    choices.base.DeviceConfig().select_device(-1)
    env,_,episodes,policy,_,_=choices.load(prefix,seed)
    _,prep=choices.folds.paths(ROOT/"e139/main",prefix)
    dyn=choices.trial.fast.Dynamics(prep/"surrogate.pkl")
    for group in dyn.models:
        for j,model in enumerate(group):
            group[j]=park.LeafTable(model)
    guard=park.brake(dyn)
    assert guard.bias is None and guard.do_bias is None and guard.extra is None
    if world=="refit":
        env.dyn=choices.trial.fast.FastDynamics(ROOT/f"e198/prefix{prefix}/surrogate.pkl")
    path=ROOT/"e201"/world/f"p{prefix}_s{seed}"/"shield_actor_1000.npz"
    with np.load(path) as file:
        base=dict(file)
    obs=env.reset(episodes)
    assert list(zip(base["day"],base["member"]))==list(episodes) and env.T==95
    trace={k:[] for k in ("air","nh4","max_do","proposed_air")}
    for t in range(limit):
        actor=policy.agent.act_det(obs)[:,0]
        proposal=choices.old.scale(actor,1000 if t<SWITCH else 900)
        if t<SWITCH:
            np.testing.assert_array_equal(park.action_to_air(proposal),base["proposed_air"][:,t])
        if 0<t<SWITCH:
            air=base["air"][:,t]
            zone=env.x["frac"][:,t]*air[:,None]
            env.state=env.dyn.step(env.state,env.x["exo"][:,t],zone,env.prev_zone,env.member)
            env.t,env.prev_air,env.prev_zone=t+1,air,zone
            obs=env.obs()
        else:
            cmd,_=guard(obs,proposal,env)
            obs,_,_,_,info=env.step(cmd)
            air=info["air"]
        values=(air,env.state[:,0],env.state[:,2:].max(axis=1),park.action_to_air(proposal))
        for key,value in zip(trace,values):
            trace[key].append(value.copy())
            if t<SWITCH:
                np.testing.assert_array_equal(value,base[key][:,t])
    if limit<95:
        print("verified prefix and first switched action",prefix,seed,world,limit,flush=True)
        return
    folder=out/world
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/f"p{prefix}_s{seed}.npz"
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream,day=base["day"],member=base["member"],
                            **{k:np.stack(v,axis=1) for k,v in trace.items()})
    path.with_suffix(".tmp").replace(path)
    print(prefix,seed,world,"complete",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("prefix",type=int,choices=(108,148))
    p.add_argument("seed",type=int,choices=range(10,15))
    p.add_argument("world",choices=("raw","refit"))
    p.add_argument("--steps",type=int,choices=range(17,96),default=95)
    a=p.parse_args()
    simulate(a.out,a.prefix,a.seed,a.world,a.steps)
