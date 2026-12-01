"""Run two fixed actor scales on the same dates with independently chosen model vintages."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"e257"))
from delayed import ROOT, park


def run(out,controller,plant,seed,world,probe=False):
    torch.set_num_threads(1)
    choices=park.choices
    choices.base.DeviceConfig().select_device(-1)
    _,_,_,policy,_,_=choices.load(controller,seed)
    data_root=ROOT/"e139/main"
    def prep(n):
        return data_root/f"prefix{n}"/"prepared"
    splits,days=choices.folds.load_days(prep(148)/"data.pkl")
    episodes=choices.old.all_episodes(splits["val"],5)
    for p in (controller,plant):
        data=pd.read_pickle(prep(p)/"data.pkl")
        assert max(data["days"]["train"]) < min(splits["val"])
    forecast=choices.trial.fast.Dynamics(prep(controller)/"surrogate.pkl")
    for group in forecast.models:
        for i,model in enumerate(group):
            group[i]=park.LeafTable(model)
    path=prep(plant)/"surrogate.pkl" if world=="raw" else ROOT/f"e198/prefix{plant}/surrogate.pkl"
    env=choices.trial.fast.BatchEnv(days,choices.trial.fast.FastDynamics(path))
    assert env.T==95 and len(episodes)==200
    if probe:
        assert controller==plant==148
    for scale in (1000,900):
        guard=park.brake(forecast)
        obs=env.reset(episodes)
        trace={k:[] for k in ("air","nh4","max_do","proposed_air")}
        for t in range(6 if probe else env.T):
            actor=policy.agent.act_det(obs)[:,0]
            proposal=choices.old.scale(actor,scale)
            cmd,_=guard(obs,proposal,env)
            obs,_,_,_,info=env.step(cmd)
            for key,values in zip(trace,(info["air"],env.state[:,0],env.state[:,2:].max(axis=1),park.action_to_air(proposal))):
                trace[key].append(values.copy())
        result={k:np.stack(v,axis=1) for k,v in trace.items()}
        if probe:
            baseline=ROOT/"e201"/world/f"p148_s{seed}"/f"shield_actor_{scale}.npz"
            with np.load(baseline) as f:
                assert list(zip(f["day"],f["member"]))==list(episodes)
                for k in result:
                    np.testing.assert_array_equal(result[k],f[k][:,:6])
        else:
            target=out/f"c{controller}_p{plant}"/world
            target.mkdir(parents=True,exist_ok=True)
            path=target/f"s{seed}_{scale}.npz"
            tmp=path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f,day=np.array([d for d,_ in episodes]),member=env.member,**result)
            tmp.replace(path)
        print(controller,plant,seed,world,scale,"verified" if probe else "complete",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("controller",type=int,choices=(108,148))
    parser.add_argument("plant",type=int,choices=(108,148))
    parser.add_argument("seed",type=int,choices=range(10,15))
    parser.add_argument("world",choices=("raw","refit"))
    parser.add_argument("--probe",action="store_true")
    a=parser.parse_args()
    run(a.out,a.controller,a.plant,a.seed,a.world,a.probe)
