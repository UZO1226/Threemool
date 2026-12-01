"""Run sensor-triggered and exposure-matched scale changes in their own closed loops."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"e257"))
from delayed import ROOT, SWITCH, park


def swap_dates(days,members,mask):
    calendar=np.unique(days)
    assert len(calendar)==40
    previous=np.r_[np.roll(calendar[:20],1),np.roll(calendar[20:],1)]
    mapping=dict(zip(calendar,previous))
    index={(day,member):i for i,(day,member) in enumerate(zip(days,members))}
    assert len(index)==len(days)
    ix=[index[mapping[day],member] for day,member in zip(days,members)]
    shuffled=mask[ix]
    for block in (calendar[:20],calendar[20:]):
        for member in np.unique(members):
            take=np.isin(days,block)&(members==member)
            np.testing.assert_array_equal(mask[take].sum(0),shuffled[take].sum(0))
    return shuffled


def rollout(env,episodes,policy,guard,base,limit,schedule=None,fast=True):
    obs=env.reset(episodes)
    diverged=np.zeros(len(obs),bool)
    traces={k:[] for k in ("air","nh4","max_do","proposed_air","cut")}
    for t in range(limit):
        trigger=obs[:,0]<3.5
        trigger &= obs[:,2:5].max(axis=1)>1.8
        cut=trigger & (t>=SWITCH) if schedule is None else schedule[:,t]
        assert t>=SWITCH or not cut.any()
        actor=policy.agent.act_det(obs)[:,0]
        proposal=np.where(cut,park.choices.old.scale(actor,900),actor)
        proposed=park.action_to_air(proposal)
        changed=diverged | cut
        if fast:
            air=base["air"][:,t].copy()
            if changed.any():
                command,_=guard(obs[changed],proposal[changed],park._Rows(env,changed))
                air[changed]=park.action_to_air(command)
            # The archived action is exact until a realized command first differs.
            zone=air[:,None]*env.x["frac"][:,t]
            env.state=env.dyn.step(env.state,env.x["exo"][:,t],zone,env.prev_zone,env.member)
            env.t,env.prev_air,env.prev_zone=t+1,air,zone
            obs=env.obs()
        else:
            command,_=guard(obs,proposal,env)
            obs,_,_,_,info=env.step(command)
            air=info["air"]
        diverged |= air!=base["air"][:,t]
        nh,do=env.state[:,0],env.state[:,2:].max(axis=1)
        for k,val in zip(traces,(air,nh,do,proposed,cut)):
            traces[k].append(val.copy())
        np.testing.assert_array_equal(nh[~diverged],base["nh4"][~diverged,t])
        np.testing.assert_array_equal(do[~diverged],base["max_do"][~diverged,t])
        np.testing.assert_array_equal(proposed[~changed],base["proposed_air"][~changed,t])
    return {k:np.stack(vals,axis=1) for k,vals in traces.items()}


def run(out,prefix,seed,world,probe=False):
    torch.set_num_threads(1)
    choices=park.choices
    choices.base.DeviceConfig().select_device(-1)
    env,_,episodes,policy,_,_=choices.load(prefix,seed)
    _,prep=choices.folds.paths(ROOT/"e139/main",prefix)
    dyn=choices.trial.fast.Dynamics(prep/"surrogate.pkl")
    for group in dyn.models:
        for i,tree in enumerate(group):
            group[i]=park.LeafTable(tree)
    if world=="refit":
        env.dyn=choices.trial.fast.FastDynamics(ROOT/f"e198/prefix{prefix}/surrogate.pkl")
    with np.load(ROOT/"e201"/world/f"p{prefix}_s{seed}"/"shield_actor_1000.npz") as file:
        base=dict(file)
    assert list(zip(base["day"],base["member"]))==list(episodes)
    steps=21 if probe else env.T
    schedule=None
    for arm in ("feedback","swap"):
        guard=park.brake(dyn)
        assert guard.bias is None and guard.do_bias is None and guard.extra is None
        result=rollout(env,episodes,policy,guard,base,steps,schedule)
        if probe:
            full=rollout(env,episodes,policy,park.brake(dyn),base,steps,schedule,fast=False)
            for k in result:
                np.testing.assert_array_equal(full[k],result[k])
        else:
            folder=out/world
            folder.mkdir(parents=True,exist_ok=True)
            path=folder/f"p{prefix}_s{seed}_{arm}.npz"
            tmp=path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f,day=base["day"],member=base["member"],**result)
            tmp.replace(path)
        schedule=swap_dates(base["day"],base["member"],result["cut"])
        print(prefix,seed,world,arm,steps,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("prefix",type=int,choices=(108,148))
    p.add_argument("seed",type=int,choices=range(10,15))
    p.add_argument("world",choices=("raw","refit"))
    p.add_argument("--probe",action="store_true")
    a=p.parse_args()
    run(a.out,a.prefix,a.seed,a.world,a.probe)
