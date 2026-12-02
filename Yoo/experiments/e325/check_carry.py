"""Independently integrate a late fixed pulse and its recovery as one uninterrupted 120-step batch."""
import argparse
from copy import copy
from pathlib import Path
import numpy as np
import torch
from overnight import PROJECT, HistoricalStudy, compare, physical_step, recovery_brake, successor
from grid_data import park


@torch.no_grad()
def check(root,seed,stage,world):
    study=HistoricalStudy(seed,root/PROJECT)
    dates=study.dates[stage]
    env=copy(study.envs[world])
    episodes=park.choices.old.all_episodes(dates,5)
    env.reset(episodes)
    env.x=dict(env.x)
    for key in ("exo","frac"):
        # Select each day/clock pair independently on the full time axis before any transitions.
        env.x[key]=np.stack([np.stack([study.days[d if t<96 else successor(d)][key][t%96]
                                      for t in range(121)]) for d,_ in episodes])
    env.T=120
    guard=recovery_brake(study.forecast)
    command=np.full(120,1000)
    command[78:84]=800
    command[84:90]=1100
    values=np.stack([physical_step(study,env,guard,np.full(len(episodes),v)) for v in command],axis=1)
    cell=study.out/stage/world
    with np.load(cell/"t78_back.npz") as trace, np.load(cell/"neutral.npz") as neutral:
        for j,k in enumerate(("air","nh4","max_do")):
            np.testing.assert_array_equal(values[:,:,j],trace[k])
        np.testing.assert_array_equal(trace["scale"],np.tile(command,(len(episodes),1)))
        print([(r["horizon"],round(r["air"],3),round(r["nh"],3)) for r in compare(trace,neutral)])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--stage",choices=("fit","check"),required=True)
    p.add_argument("--world",choices=("raw","refit"),required=True)
    a=p.parse_args()
    check(a.root,a.seed,a.stage,a.world)
