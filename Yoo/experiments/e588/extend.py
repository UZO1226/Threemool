"""Continue each guarded aeration path to the end of the second day."""
from argparse import ArgumentParser
from copy import copy
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e583 import priced
from e581.verify import integrate

pi = priced.past.dose.pi
PROJECT = "e588_second_evening"


@torch.no_grad()
def continuation(study, world, dates, prefix):
    env = copy(study.envs[world])
    env.reset(pi.old.all_episodes(dates, 5))
    assert env.T == 95
    past = [study.days[str(np.datetime64(d)+1)] for d, _ in env.episodes]
    for key in ("exo", "frac"):
        env.x[key] = np.concatenate((env.x[key], np.stack([item[key] for item in past])), axis=1)
    env.T = 191
    phase = 2*np.pi*(12+15*np.arange(192))/1440
    np.testing.assert_allclose(env.x["exo"][0,:,2:4], np.column_stack((np.sin(phase),np.cos(phase))), atol=1e-6)
    guard = pi.recovery_brake(study.forecast)
    extra = []
    for t in range(191):
        if t >= 116:
            obs = env.obs()
            action, _ = guard(obs, study.agent.act_det(obs)[:,0], env)
            _, _, _, _, info = env.step(action)
            air = info["air"]
        else:
            air = prefix[:,t,0]
            zone = air[:,None]*env.x["frac"][:,t]
            env.state = env.dyn.step(env.state, env.x["exo"][:,t], zone, env.prev_zone, env.member)
            env.prev_air, env.prev_zone = air, zone
            env.t += 1
        row = np.column_stack((air, env.state[:,0], env.state[:,2:].max(axis=1)))
        if t < 120:
            np.testing.assert_array_equal(row, prefix[:,t])
        else:
            extra.append(row)
    tail = np.stack(extra, axis=1)
    assert env.t == env.T and np.isfinite(tail).all()
    return tail


def run(root, seed, pilot):
    study = pi.HistoricalStudy(seed, root/PROJECT)
    for stage in ("fit","check"):
        for world in pi.WORLDS:
            day, member, _, paths, neutral, _ = priced.grouped.load_run(root, seed, stage, world)
            np.testing.assert_array_equal(day, np.repeat(study.dates[stage], 5))
            tails = []
            for i, prefix in enumerate([neutral, *paths]):
                tails.append(continuation(study, world, study.dates[stage], prefix))
                if pilot and i == 1:
                    return
            np.savez_compressed(study.out/f"{stage}_{world}.npz", day=day, member=member,
                                neutral=tails[0], tails=np.stack(tails[1:]))


def load(root, seed, stage, world):
    day, member, routes, paths, neutral, _ = priced.grouped.load_run(root, seed, stage, world)
    with np.load(root/PROJECT/f"s{seed}"/f"{stage}_{world}.npz") as f:
        np.testing.assert_array_equal(day, f["day"])
        np.testing.assert_array_equal(member, f["member"])
        return day, member, routes, np.concatenate((paths, f["tails"]), axis=2), np.concatenate((neutral, f["neutral"]),axis=1)


def summarize(root):
    previous = pd.read_csv(HERE.parent/"e587"/"decisions.csv")
    ref = pd.read_csv(HERE.parent/"e587"/"metrics.csv").set_index(["seed","stage","world","method","end"])
    metrics, residual = [], []
    for (seed,stage,world), log in previous.groupby(["seed","stage","world"]):
        day, member, routes, paths, neutral = load(root, seed, stage, world)
        rr = np.arange(len(day))
        use = pd.MultiIndex.from_arrays([day,member]).get_indexer(pd.MultiIndex.from_frame(log[["day","member"]]))
        assert (use>=0).all()
        for method in ("joint","period"):
            label = np.zeros(len(day),int)
            label[use] = log[method]
            trace = paths[routes[label,rr],rr]
            key = dict(seed=seed,stage=stage,world=world,method=method)
            values = {}
            for end in (95,120,191):
                off = integrate(neutral,end)
                diff = integrate(trace,end)-off
                saving = -100*diff[0]/off[0]
                water = (diff[1:] <= np.array([0.,0.,.05])+1e-9).all()
                metrics.append(dict(**key,end=end,saving=saving, water=water, half=water and saving>=.5-1e-9,
                                    **dict(zip(("air","nh","do","mean_nh"),diff))))
                if end < 191:
                    v = ref.loc[seed,stage,world,method,end]
                    np.testing.assert_allclose([*diff,saving],v[["air","nh","do","mean_nh","saving"]].to_numpy(float),atol=1e-8,rtol=0)
                values[end] = diff
            tail = integrate(trace[:,120:],71)-integrate(neutral[:,120:],71)
            np.testing.assert_allclose(values[120][:3]+tail[:3], diff[:3],atol=1e-8,rtol=0)
            np.testing.assert_allclose((120*values[120][3]+71*tail[3])/191,diff[3],atol=1e-10)
            residual.append(dict(**key,fixed_volume_pct=-100*values[120][0]/off[0],
                                 **dict(zip(("tail_air","tail_nh","tail_do","tail_mean_nh"),tail))))
    pd.DataFrame(metrics).to_csv(HERE/"metrics.csv",index=False)
    pd.DataFrame(residual).to_csv(HERE/"tail.csv",index=False)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--pilot",action="store_true")
    a=p.parse_args()
    if a.seed is None:
        summarize(a.root)
    else:
        run(a.root,a.seed,a.pilot)
