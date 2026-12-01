"""Apply a lower conditional airflow quantile to frozen DARROW control policies."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("marginal_floor", HERE.parent / "e217/replay.py")
prior = module_from_spec(spec)
spec.loader.exec_module(prior)
choices, park = prior.choices, prior.park
BINS = [2., 3., 3.5, 4., 5.]


def limits(days, train):
    nh = np.concatenate([days[d]["state"][:, 0] for d in train])
    air = np.concatenate([days[d]["air"] for d in train])
    levels = np.searchsorted(BINS, nh, side="left")
    return np.stack([np.quantile(air[levels == i], [.05, .5]) for i in range(6)])


def run(root, world, seed):
    torch.set_num_threads(1)
    choices.base.DeviceConfig().select_device(-1)
    fold, prep = choices.folds.paths(root / "e139/main", 108)
    split, days = choices.folds.load_days(prep/"data.pkl")
    quantiles = limits(days, split["train"])
    path = prep if world == "raw" else root/"e198/prefix108"
    dyn = choices.trial.fast.FastDynamics(path/"surrogate.pkl")
    arms = ("q05", "median") if seed is None else ("shield", "actor", "rule")
    if seed is not None:
        policy = choices.trial.factory("fcsrl", seed, prep, choices.base.common.config(66))
        policy.load(fold/f"fcsrl/seed_{seed}/model_final")
        predictive = choices.trial.fast.Dynamics(prep/"surrogate.pkl")
        for member in predictive.models:
            for i, model in enumerate(member):
                member[i] = park.LeafTable(model)
    fit = pd.read_csv(HERE.parent/"e214/dates.csv")
    for label, dates in (("early", split["val"]), ("fit", fit.loc[fit.replay_free, "day"].tolist())):
        assert set(dates).issubset(split["train" if label=="fit" else "val"])
        env = choices.trial.fast.BatchEnv({d:days[d] for d in dates}, dyn)
        episodes = choices.old.all_episodes(dates, 5)
        cell = root/f"e218/{label}/{world}"/("lookup" if seed is None else f"s{seed}")
        cell.mkdir(parents=True, exist_ok=True)
        for arm in arms:
            file = cell/f"{arm}.npz"
            if file.exists():
                continue
            if arm == "shield":
                guard = park.brake(predictive)
            obs = env.reset(episodes)
            trace = {k:[] for k in ("before","requested","air","nh4","max_do")}
            for _ in range(95):
                current = obs[:,0].copy()
                band = np.searchsorted(BINS,current,side="left")
                lower = quantiles[band,0]
                if seed is None:
                    request = quantiles[band, int(arm=="median")]
                else:
                    command = policy.act_det(obs)[:,0]
                    if arm=="rule":
                        command = np.clip(command + np.select([current>=4, current<=2],[.25,-.25]), -1, 1)
                    elif arm=="shield":
                        command, _ = guard(obs, command, env)
                    request = park.action_to_air(command)
                flow = np.maximum(request,lower)
                obs, _, _, done, info = env.step(park.air_to_action(flow))
                for k, v in zip(trace,(current,request,info["air"],env.state[:,0],env.state[:,2:].max(1))):
                    trace[k].append(v.copy())
            assert done
            tmp = file.with_suffix(".part.npz")
            np.savez_compressed(tmp, **{k:np.stack(v,axis=1) for k,v in trace.items()},
                                quantiles=quantiles, day=[d for d,_ in episodes],member=env.member)
            tmp.replace(file)
            print(label, world, seed, arm, flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("world",choices=("raw","refit"))
    p.add_argument("seed",nargs="?",type=int,choices=range(10,15))
    a=p.parse_args()
    run(a.root,a.world,a.seed)
