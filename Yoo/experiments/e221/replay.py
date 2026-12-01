"""Replay a policy with a training-record dwell limit after its normal action selection."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("conditional_floor", HERE.parent/"e218/replay.py")
parent = module_from_spec(spec)
spec.loader.exec_module(parent)
choices, park = parent.choices, parent.park


def limit(nh, base, q25, median, count, left, n, m):
    low = base <= q25
    trigger = (left == 0) & low & (count >= n)
    remaining = np.where(trigger, m, left)
    forcing = remaining > 0
    flow = np.where(forcing, np.maximum(base, median), base)
    tracked = ~forcing & low & ((count > 0) | (nh >= 2))
    return flow, np.where(tracked,count+1,0), np.maximum(remaining-1,0), trigger, forcing


def run(root, world, arm, seed):
    torch.set_num_threads(1)
    choices.base.DeviceConfig().select_device(-1)
    fold, prep = choices.folds.paths(root/"e139/main",108)
    split, days = choices.folds.load_days(prep/"data.pkl")
    q05, median = parent.limits(days,split["train"]).T
    quant = pd.read_csv(root/"e220/quantiles.csv")
    q25 = quant["0.25"].to_numpy()
    np.testing.assert_allclose(median,quant["0.5"],rtol=0,atol=1e-8)
    assert np.all((q05<q25) & (q25<median))
    train = pd.read_csv(root/"e220/episodes_raw.csv").query("period=='fit108' and 2<=initial<=4")
    lengths = train.query("kind=='low25'").length
    caps = [int(lengths.max()), int(np.ceil(lengths.quantile(.95))), int(lengths.median())]
    m = int(train.query("kind=='high50'").length.median())
    assert caps == [12,9,6] and m == 13
    env_type = choices.trial.fast.BatchEnv
    if arm=="ppo":
        sys.path.insert(0,str(HERE.parent/"e174"))
        import history as h
        policy = h.factory("ppo",seed,h.prep,h.base.common.config(66))
        policy.load(h.OUT/"ppo"/f"seed_{seed}/model_final")
        env_type = h.HistoryEnv
    else:
        predictive = choices.trial.fast.Dynamics(prep/"surrogate.pkl")
        for row in predictive.models:
            for i, model in enumerate(row):
                row[i] = park.LeafTable(model)
        if arm=="actor":
            policy = choices.trial.factory("fcsrl",seed,prep,choices.base.common.config(66))
            policy.load(fold/f"fcsrl/seed_{seed}/model_final")
    ds = split["val"]
    episodes = choices.old.all_episodes(ds,5)
    dynamics = choices.trial.fast.FastDynamics((prep if world=="raw" else root/"e198/prefix108")/"surrogate.pkl")
    env = env_type({d:days[d] for d in ds},dynamics)
    for n in caps[:1] if arm=="actor" else caps:
        dest = root/f"e221/{world}/{arm}/s{seed}_n{n}.npz"
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        obs = env.reset(episodes)
        if arm!="ppo":
            guard = park.brake(predictive)
        count = np.zeros(len(obs),int)
        left = np.zeros_like(count)
        trace = {k:[] for k in ("before","base","air","trigger","forcing","nh4","max_do")}
        for _ in range(95):
            nh = obs[:,0].copy()
            band = np.searchsorted(parent.BINS,nh)
            cmd = park.air_to_action(q05[band]) if arm=="lookup" else policy.act_det(obs)[:,0]
            if arm!="ppo":
                cmd,_ = guard(obs,cmd,env)
            base = np.maximum(q05[band],park.action_to_air(cmd))
            flow,count,left,trigger,forcing = limit(nh,base,q25[band],median[band],count,left,n,m)
            obs,_,_,done,info = env.step(park.air_to_action(flow))
            for series,v in zip(trace.values(),(nh,base,info["air"],trigger,forcing,env.state[:,0],env.state[:,2:].max(1))):
                series.append(v.copy())
        assert done
        tmp=dest.with_suffix(".part.npz")
        np.savez_compressed(tmp,**{k:np.stack(v,1) for k,v in trace.items()},
                            day=[d for d,_ in episodes],member=env.member)
        tmp.replace(dest)
        print(world,arm,seed,n,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("world",choices=("raw","refit"))
    p.add_argument("arm",choices=("actor","lookup","ppo"))
    p.add_argument("seed",type=int)
    a=p.parse_args()
    run(a.root,a.world,a.arm,a.seed)
