"""Collect the seven paired end states and volumes in the original physical batch."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "e293"))
from run_scenarios import HistoricalStudy, PROJECT as PARENT, WORLDS, library, park, publish
from scenario_inputs import nearest_dates, opening_observation, scenario_record
from verify_donor_replay import run_pair
from profiles import PROFILES, STARTS, copy_env, physical_step, recovery_brake

PROJECT = "e296_terminal_value"


@torch.no_grad()
def collect(study, world, records, days):
    env = type(study.envs[world])(records, study.plants[world])
    episodes = park.choices.old.all_episodes(days, 5)
    opening = env.reset(episodes)
    n = len(episodes)
    neutral_air = []
    endings, savings = [], []
    neutral_guard = recovery_brake(study.forecast)
    for start in STARTS:
        assert env.t == start
        states, volumes = [], []
        branches = [env, *(copy_env(env) for _ in PROFILES[1:])]
        for index, profile in enumerate(PROFILES):
            branch = branches[index]
            guard = neutral_guard if index == 0 else recovery_brake(study.forecast)
            flows = np.stack([physical_step(study, branch, guard, np.full(n, profile[t//6]))[:,0]
                              for t in range(12)], axis=1)
            if index == 0:
                neutral_air.append(flows)
            states.append(branch.obs().copy())
            volumes.append(.25 * flows.sum(axis=1))
        endings.append(np.stack(states, axis=1))
        savings.append(volumes[0][:,None] - np.stack(volumes[1:], axis=1))
    rest = [physical_step(study, env, neutral_guard, np.full(n, 1000))[:,0] for _ in range(env.t, env.T)]
    all_air = np.concatenate([*neutral_air, np.stack(rest, axis=1)], axis=1)
    assert all_air.shape == (n,95)
    return dict(opening=opening, terminal=np.stack(endings, axis=1), during=np.stack(savings, axis=1),
                volume=.25*all_air.sum(axis=1), day=np.array([d for d,_ in episodes]), member=env.member.copy())


def check_replay(study, world, records, days, short, full, code=11):
    sys.path.insert(0, str(EXP / "e295"))
    from verify_terminal_observations import recover

    delta, neutral, changed = run_pair(study, world, records, days, code)
    np.testing.assert_allclose(delta, full[:,code], atol=1e-9, rtol=0)
    slot, profile = divmod(code-1, 3)
    start = STARTS[slot]
    episodes = park.choices.old.all_episodes(days, 5)
    env = type(study.envs[world])(records, study.plants[world])
    for trace, j in ((neutral,0), (changed,profile+1)):
        obs = recover(trace, env, episodes)
        np.testing.assert_array_equal(obs[start+12], short["terminal"][:,slot,j])
    diff = .25*(neutral["air"] - changed["air"])
    np.testing.assert_array_equal(diff[:,:start], 0)
    gain = short["during"][:,slot,profile]
    np.testing.assert_allclose(gain, diff[:,start:start+12].sum(axis=1), atol=1e-9, rtol=0)
    np.testing.assert_allclose(full[:,code,0]-gain, diff[:,start+12:].sum(axis=1), atol=1e-9, rtol=0)


def history(root, study, world, dates, probe=False):
    archive = root/"e292_calendar_coverage"/f"s{study.seed}"/"training"/world
    folder = study.out/"history"/world
    folder.mkdir(parents=True, exist_ok=True)
    groups = {}
    for day in dates:
        if (folder/f"{day}.npz").exists() and not probe:
            continue
        with np.load(archive/f"{day}.npz") as f:
            batch = tuple(f["weekly_batch"].tolist() if "weekly_batch" in f else study.dates["fit"])
        groups.setdefault(batch, []).append(day)
    for batch, required in groups.items():
        data = collect(study, world, study.days, batch)
        outcomes = []
        for day in batch:
            with np.load(archive/f"{day}.npz") as f:
                ix = np.flatnonzero(data["day"] == day)
                np.testing.assert_array_equal(data["member"][ix], f["member"])
                np.testing.assert_array_equal(data["opening"][ix], np.repeat(f["obs"][None],5,axis=0))
                np.testing.assert_allclose(data["volume"][ix], f["volume"], atol=1e-9,rtol=0)
                outcomes.append(f["outcomes"])
        full = np.concatenate(outcomes)
        np.testing.assert_array_equal(data["day"], np.repeat(batch,5))
        check_replay(study, world, study.days, batch, data, full)
        for day in required:
            ix = np.flatnonzero(data["day"] == day)
            during = data["during"][ix]
            tail = full[ix,1:,0].reshape(5,7,3) - during
            publish(folder/f"{day}.npz", day=np.array(day), batch=batch, member=data["member"][ix],
                    terminal=data["terminal"][ix], during=during, tail=tail)
        print(study.seed, world, "historical batch verified", len(required), required[0], flush=True)
        if probe:
            break


def scenario(root, study, world, day, stage, donors, model, probe=False):
    folder = study.out/"scenarios"/stage/world
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/f"{day}.npz"
    if path.is_file() and not probe:
        return path
    source = root/PARENT/f"s{study.seed}"/"forecasts"/stage/f"{day}_current_start_{world}.npz"
    x = opening_observation(study.days[day])
    near = nearest_dates(day,x,model["day"],model["obs"],model["sd"])
    assert day not in near and (stage == "fit" or (near < day).all())
    records = {f"q00s{i}":scenario_record(x,donors[d]["exo"],donors[d]["frac"]) for i,d in enumerate(near)}
    with np.load(source) as f:
        np.testing.assert_array_equal(f["opening"],x)
        np.testing.assert_array_equal(f["neighbors"],near)
        data = collect(study,world,records,list(records))
        np.testing.assert_array_equal(data["opening"],np.repeat(x[None],20,axis=0))
        np.testing.assert_array_equal(data["member"],np.tile(np.arange(5),4))
        np.testing.assert_allclose(data["volume"],f["volume"].ravel(),atol=1e-9,rtol=0)
        if probe:
            check_replay(study,world,records,list(records),data,f["delta"].reshape(20,22,4))
    publish(path, day=np.array(day), opening=x, neighbors=near, terminal=data["terminal"], during=data["during"])
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=range(10,15))
    p.add_argument("--probe",action="store_true")
    p.add_argument("--worlds",nargs="+",choices=WORLDS,default=WORLDS)
    a = p.parse_args()
    study = HistoricalStudy(a.seed, a.root/PROJECT)
    model, donors = library(a.root,study)
    for w in a.worlds:
        with (study.out/f".collection_{w}.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            history(a.root,study,w,model["day"],a.probe)
            if a.probe:
                print("forecast verified", scenario(a.root,study,w,study.dates["fit"][0],"fit",donors,model,True),flush=True)
