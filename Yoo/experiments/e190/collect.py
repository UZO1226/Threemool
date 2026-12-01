"""Paired minimum and maximum air branches on the frozen e139 selector."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e144"))
import choices

OBS = ["nh4","no3","do1","do2","do3","flow","temp","sin","cos","in_nh4","prev_air"]


def rows(env, policy, dates, partitions, archive=None):
    episodes = [(day, i % 5) for i,day in enumerate(dates)]
    env.reset(episodes)
    previous = []
    rows_out = []
    for t in range(89):
        if archive is not None and t:
            air, states = archive
            env.t = t
            env.state = states[:,t-1].copy()
            env.prev_air = air[:,t-1].copy()
            env.prev_zone = env.prev_air[:,None]*env.x["frac"][:,t-1]
        obs = env.obs()
        current = env.state[:,0].copy()
        if t >= 4 and t % 4 == 0:
            ids = np.flatnonzero(current <= 4.)
            if len(ids):
                actions = np.clip(policy.agent.act_det(obs[ids])+choices.study.OFFSETS,-1,1)
                ends = np.column_stack([actions.min(1),actions.max(1)])
                nh, do = choices.branch(env, env.dyn, ids.repeat(2), ends.ravel(), policy)
                nh = nh.reshape(-1,2,5)
                do = do.reshape(-1,2,5)
                frame = pd.DataFrame(obs[ids],columns=OBS)
                frame["day"] = [dates[i] for i in ids]
                frame["split"] = [partitions[i] for i in ids]
                frame["step"] = t
                frame["low"], frame["high"] = ends.T
                frame["base_score"] = policy.risk.predict(np.column_stack([obs[ids],ends[:,0]]))[:,0]
                frame["d15"] = (current-previous[-1])[ids]
                frame["d60"] = (current-previous[-4])[ids]
                for j,key in enumerate(("low","high")):
                    for member in range(5):
                        frame[f"{key}_nh{member}"] = nh[:,j,member]
                        frame[f"{key}_do{member}"] = do[:,j,member]
                rows_out.append(frame)
        previous.append(current)
        if archive is None and t<88:
            env.step(policy.act_det(obs)[:,0])
    return pd.concat(rows_out,ignore_index=True)


def run(prefix,seed,out):
    torch.set_num_threads(1)
    choices.base.DeviceConfig().select_device(-1)
    env,_,episodes,policy,air,states = choices.load(prefix,seed)
    dev = sorted({day for day,_ in episodes})
    train = sorted(set(env.day_data)-set(dev))
    assert len(train)==prefix and len(dev)==40 and max(train)<min(dev)
    split = ["fit" if i < 3*prefix//4 else "cal" for i in range(prefix)]
    train_rows = rows(env,policy,train,split)
    indices = [episodes.index((day,i%5)) for i,day in enumerate(dev)]
    dev_rows = rows(env,policy,dev,["dev"]*40,(air[indices],states[indices]))
    raw = pd.concat([train_rows,dev_rows],ignore_index=True)
    path = out/f"p{prefix}_s{seed}.csv.gz"
    raw.to_csv(path,index=False,mode="x")
    print(prefix,seed,len(raw),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("prefix",type=int)
    p.add_argument("seed",type=int)
    a=p.parse_args()
    run(a.prefix,a.seed,a.out)
