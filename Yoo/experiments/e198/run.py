"""Evaluate frozen e192 policies from reset under two alternate evaluators."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e197"))
import diagnose

sys.path.insert(0, str(HERE.parent/"e192"))
import ablate

choices = diagnose.choices


def prepare(out, prefix):
    _, prep = choices.folds.paths(choices.ROOT/"e139/main",prefix)
    data = pd.read_pickle(prep/"data.pkl")
    dates = data["days"]["train"]
    later = data["days"]["val"]
    assert len(dates)==prefix and len(later)==40 and max(dates)<min(later)
    folder = out/f"prefix{prefix}"
    folder.mkdir()
    choices.folds.train_gbm(data["data"].loc[dates[0]:dates[-1]],dict(train=dates,val=dates[int(.8*prefix):]),
                            folder/"surrogate.pkl",seed=198)
    dyn = choices.trial.fast.FastDynamics(folder/"surrogate.pkl")
    _, days = choices.folds.load_days(prep/"data.pkl")
    rows = []
    for day in later:
        d = days[day]
        z = d["zone"][:-1]
        prev = np.vstack((z[:1],z[:-1]))
        for m in range(5):
            y = dyn.step(d["state"][:-1],d["exo"][:-1],z,prev,np.full(len(z),m))
            err = abs(y-d["state"][1:]).mean(0)
            rows.append(dict(day=day, member=m, nh=err[0],do1=err[2],do2=err[3],do3=err[4]))
    result=pd.DataFrame(rows)
    result.to_csv(folder/"refit_mae.csv",index=False)
    print(prefix,result[["nh","do1","do2","do3"]].mean().to_dict(),flush=True)


def rollout(env, episodes, policy, arm, model):
    obs=env.reset(episodes)
    trace={k:[] for k in ("air","nh4","max_do","kind","executed","selected","actor")}
    for t in range(env.T):
        actor=np.clip(policy.agent.act_det(obs)[:,0],-1,1)
        selected=policy.act_det(obs)[:,0]
        kind=ablate.classify(actor,selected,obs[:,0])
        if arm=="actor":
            cmd=actor
        elif arm=="selector":
            cmd=selected
        else:
            cmd=np.where(kind==ablate.ARMS.index(arm),actor,selected)
        if model=="interpolated":
            air=choices.old.action_to_air(cmd)
            frac=env.x["frac"][:,t]
            state=diagnose.interpolate(env.dyn,env.state,env.x["exo"][:,t],air,frac,env.prev_zone,env.member)
            env.state,env.prev_zone,env.prev_air,env.t=state,frac*air[:,None],air,t+1
            obs=env.obs()
        else:
            obs,_,_,_,info=env.step(cmd)
            air=info["air"]
        for k,v in (("air",air),("nh4",env.state[:,0]),("max_do",env.state[:,2:].max(axis=1)),
                    ("kind",kind),("executed",cmd),("selected",selected),("actor",actor)):
            trace[k].append(v.copy())
    return {k:np.stack(v,axis=1) for k,v in trace.items()}


def evaluate(out,p,s,model):
    dest=out/model/f"p{p}_s{s}"
    dest.mkdir(parents=True)
    env,_,ep,pol,_,_=choices.load(p,s)
    if model=="refit":
        env.dyn=choices.trial.fast.FastDynamics(out/f"prefix{p}/surrogate.pkl")
    if model=="interpolated" and s==10:
        for arm in ("selector","high_cut"):
            raw=rollout(env,ep,pol,arm,"raw")
            with np.load(choices.ROOT/f"e192/p{p}_s{s}/{arm}.npz") as frozen:
                for k,v in raw.items(): np.testing.assert_array_equal(v,frozen[k])
    for arm in ablate.ARMS:
        trace=rollout(env,ep,pol,arm,model)
        if arm=="selector":
            base=trace
        else:
            # Until the first different command both trajectories traverse the same state.
            unchanged=np.logical_and.accumulate(trace["executed"]==base["executed"],axis=1)
            for k in ("air","nh4","max_do"):
                np.testing.assert_array_equal(trace[k][unchanged],base[k][unchanged])
        np.savez_compressed(dest/(arm+".npz"),**trace,day=np.array([d for d,_ in ep]),member=env.member)
    print(p,s,model,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("prefix",type=int,choices=[108,148])
    parser.add_argument("model",choices=["prepare","interpolated","refit"])
    parser.add_argument("seed",type=int,choices=range(10,15),nargs="?")
    args=parser.parse_args()
    torch.set_num_threads(1)
    choices.base.DeviceConfig().select_device(-1)
    if args.model=="prepare": prepare(args.out,args.prefix)
    else: evaluate(args.out,args.prefix,args.seed,args.model)
