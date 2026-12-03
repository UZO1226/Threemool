"""Exchange frozen candidate-ranking models between FCSRL actors."""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e1201"))
from review_effects import read_days, estimates, original_meter
from cross import ARCHIVE, ROOT, PREFIXES, dates, folds

OUT = Path(os.environ.get("E1202_OUT",ROOT/"e1202"))
TABLES = Path(os.environ.get("E1202_TABLES",HERE))


def path(actor, scorer, world, seed):
    if scorer == 0 or scorer == actor:
        arm = "base" if scorer == 0 else "base_risk"
        return ROOT/f"e1201/p{actor}_m{world}_{arm}_{seed}.npz"
    return OUT/f"actor{actor}_risk{scorer}_model{world}_seed{seed}.npz"


def run(seed):
    torch.set_num_threads(1)
    folds.base.DeviceConfig().select_device(-1)
    group, keep = dates(148)
    days = group[keep]
    padded = np.where(keep,group,days[0]).tolist()
    splits, records = folds.load_days(ARCHIVE/"prefix148/prepared/data.pkl")
    assert splits["val"] == list(group)
    records = {day:records[day] for day in days}
    for actor, scorer in (PREFIXES, PREFIXES[::-1]):
        folder = ARCHIVE/f"prefix{actor}"
        agent = folds.trial.factory("fcsrl",seed,folder/"prepared",folds.base.common.config(66))
        agent.load(folder/f"fcsrl/seed_{seed}/model_final")
        with (ARCHIVE/f"prefix{scorer}/evaluated/seed_{seed}/risk.pkl").open("rb") as stream:
            regressors = pickle.load(stream)
        policy = folds.study.LocalPolicy(agent,folds.study.FastRate(regressors),0)
        for world in PREFIXES:
            dynamics = folds.trial.fast.FastDynamics(ARCHIVE/f"prefix{world}/prepared/surrogate.pkl")
            env = folds.trial.fast.BatchEnv(records,dynamics)
            folds.old.env = env
            air, states = folds.old.rollout(policy,padded,1000,keep=True)
            # Check all first commands against direct sklearn scoring in the same batch shape.
            obs = env.reset(folds.old.all_episodes(padded,5))
            nominal = agent.act_det(obs)
            candidates = np.clip(nominal+folds.study.OFFSETS,-1,1)
            scores = np.stack([folds.study.slow_rates(regressors,np.column_stack([obs,c])).sum(1)
                               for c in candidates.T],axis=1)
            expected = candidates[np.arange(len(obs)),scores.argmin(1)]
            np.testing.assert_allclose(air[:,0],folds.old.action_to_air(expected),atol=1e-8,rtol=0)
            valid = np.repeat(keep,5)
            np.savez_compressed(path(actor,scorer,world,seed),days=days,air=air[valid],states=states[valid])
    return seed


def report():
    calendar, mask = dates(148)
    days = calendar[mask]
    meter = original_meter(days)
    levels, contrasts, decisions = [], [], []
    for world in PREFIXES:
        cell = {}
        for actor in PREFIXES:
            for scorer in (0,*PREFIXES):
                v = np.stack([read_days(path(actor,scorer,world,s),days,meter) for s in range(10,15)])
                cell[actor,scorer] = v
                levels.append([world,actor,scorer,*v.mean((0,1))])
        for actor in PREFIXES:
            effect = estimates(cell[actor,108]-cell[actor,148],days)
            contrasts.append([world,"scorer108_minus148",actor,*effect.ravel()])
            if actor==148:
                air, nh, do = effect
                transferred = nh[2]<0
                joint = transferred and air[0]<=-1 and air[2]<0 and do[2]<=0
                decisions.append([world,transferred,joint])
        for scorer in PREFIXES:
            effect = estimates((cell[108,scorer]-cell[108,0])-(cell[148,scorer]-cell[148,0]),days)
            contrasts.append([world,"selection_gain_actor108_minus148",scorer,*effect.ravel()])
    TABLES.mkdir(exist_ok=True,parents=True)
    for name,rows,columns in (
        ("levels",levels,"world actor scorer air_pct nh4_min do_min"),
        ("contrasts",contrasts,"world contrast fixed air air_lo air_hi nh nh_lo nh_hi do do_lo do_hi"),
        ("gates",decisions,"world nh_transfer joint")):
        frame = pd.DataFrame(rows,columns=columns.split())
        frame.to_csv(TABLES/f"{name}.csv",index=False)
        print(frame.round(3).to_string(index=False),flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        for seed in pool.map(run,range(10,15)):
            print("completed seed",seed,flush=True)
    report()
