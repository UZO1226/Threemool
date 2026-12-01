"""Replay a published policy on one evaluation day and locate changed violation indicators."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "e272"))
from score_samples import HistoricalStudy, ROOT, park
from head import load_head
from darrow_env import BatchEnv, Dynamics


def replay(out, seed, period, world, date):
    method = "shield_reflect"
    folder = out / f"s{seed}"
    root = folder / method
    rule = pd.read_csv(folder/"selection.csv").set_index("method").loc[method]
    name = "_".join(x.hex() for x in (float(rule.scale),0.,0.)) + ".npz"
    with np.load(root/period/world/name) as f:
        days, members = f["day"], f["member"]
        pick = days == date
        np.testing.assert_array_equal(members[pick],np.arange(5))
        assert len(days)==200 and date in np.unique(days)[20:]
        selected = f["outcomes"][pick]
    study = HistoricalStudy(seed,out)
    load_head(study.agent,study.checkpoint,root/"head.npz")
    model = study.prep/"surrogate.pkl" if world=="raw" else ROOT/"e198/prefix108/surrogate.pkl"
    env = BatchEnv(study.days,Dynamics(model))
    obs = env.reset(list(zip(days[pick],members[pick])))
    guard = park.brake(study.forecast)
    outputs = []
    # Retain the original actor inference batch shape and row positions. Only the five
    # selected episodes run in the plant; the actor has no interactions between rows.
    actor_input = np.zeros((len(days),obs.shape[1]),dtype=obs.dtype)
    for _ in range(env.T):
        actor_input[pick] = obs
        action,_ = guard(obs,study.agent.act_det(actor_input)[pick,0],env)
        obs,_,_,_,info = env.step(action)
        outputs.append(np.column_stack([info["air"],env.state[:,0],env.state[:,2:].max(axis=1)]))
    after = np.stack(outputs,axis=1)
    totals = np.column_stack([np.add.accumulate(.25*after[:,:,0],axis=1)[:,-1],
                              15*(after[:,:,1]>4).sum(axis=1),15*(after[:,:,2]>2).sum(axis=1)])
    np.testing.assert_array_equal(totals,selected)
    source = (ROOT/"e201"/world/f"p108_s{seed}/shield_actor_1000.npz" if period=="early"
              else ROOT/"e260_cross/c108_p108"/world/f"s{seed}_1000.npz")
    with np.load(source) as f:
        np.testing.assert_array_equal(f["day"],days)
        np.testing.assert_array_equal(f["member"],members)
        before = np.stack([f[k][pick] for k in ("air","nh4","max_do")],axis=-1)
    for column,limit,label in ((1,4,"NH4"),(2,2,"max_DO")):
        old, new = before[:,:,column], after[:,:,column]
        changed = (old>limit) != (new>limit)
        for member,t in zip(*np.where(changed)):
            print(date,world,label,"member",member,"transition",t,
                  "baseline",old[member,t],"policy",new[member,t],flush=True)
    print("All five per-member air and violation totals exactly match the published run.",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    p.add_argument("period",choices=("early","late"))
    p.add_argument("world",choices=("raw","refit"))
    p.add_argument("date")
    a=p.parse_args()
    replay(a.out,a.seed,a.period,a.world,a.date)
