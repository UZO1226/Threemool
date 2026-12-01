"""Replay recorded schedules, NH4-conditional quantiles and exact policy air budgets."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e218"))
from timing import match_shape, choices, park
from replay import BINS


def run(root, world):
    _, prep = choices.folds.paths(root/"e139/main",108)
    split, days = choices.folds.load_days(prep/"data.pkl")
    train = split["train"]
    nh = np.concatenate([days[d]["state"][:,0] for d in train])
    flow = np.concatenate([days[d]["air"] for d in train])
    band = np.searchsorted(BINS,nh)
    lookup = {q:np.array([np.quantile(flow[band==i],q/100) for i in range(6)]) for q in (25,40)}
    fit = pd.read_csv(HERE.parent/"e214/dates.csv").query("replay_free").day.tolist()
    dyn = choices.trial.fast.FastDynamics((prep if world=="raw" else root/"e198/prefix108")/"surrogate.pkl")
    for block, ds in (("early",split["val"]),("fit",fit)):
        assert set(ds)<=set(split["val" if block=="early" else "train"])
        episodes = choices.old.all_episodes(ds,5)
        record = np.stack([days[d]["air"][:-1] for d,_ in episodes])
        schedules = {f"record{k}":record*k/100 for k in (95,90,85)}
        if block=="early":
            for s in range(10,15):
                with np.load(root/f"e221/{world}/actor/s{s}_n12.npz") as z:
                    np.testing.assert_array_equal(z["day"],[d for d,_ in episodes])
                    np.testing.assert_array_equal(z["member"],[i for _,i in episodes])
                    schedules[f"matched{s}"] = match_shape(record,z["air"].mean(1),0.)
                    np.testing.assert_allclose(schedules[f"matched{s}"].sum(1)/4,z["air"].sum(1)/4,rtol=0,atol=1e-6)
        env = choices.trial.fast.BatchEnv({d:days[d] for d in ds},dyn)
        for name in [*schedules,"q25","q40"]:
            dest=root/f"e222/{block}/{world}/{name}.npz"
            if dest.exists():
                continue
            obs=env.reset(episodes)
            air,nh4,max_do=[],[],[]
            for t in range(95):
                proposed = schedules[name][:,t] if name in schedules else lookup[int(name[1:])][np.searchsorted(BINS,obs[:,0])]
                obs,_,_,done,info=env.step(park.air_to_action(proposed))
                np.testing.assert_allclose(proposed,info["air"],rtol=0,atol=1e-8)
                air.append(info["air"].copy())
                nh4.append(env.state[:,0].copy())
                max_do.append(env.state[:,2:].max(1))
            assert done
            dest.parent.mkdir(parents=True,exist_ok=True)
            tmp=dest.with_suffix(".part.npz")
            np.savez_compressed(tmp,day=[d for d,_ in episodes],member=env.member,
                                air=np.stack(air,1),nh4=np.stack(nh4,1),max_do=np.stack(max_do,1))
            tmp.replace(dest)
            print(block,world,name,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("world",choices=("raw","refit"))
    a=parser.parse_args()
    run(a.root,a.world)
