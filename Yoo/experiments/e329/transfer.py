"""Run the fixed upstream 002 and 012 aeration schedules on the existing shielded FCSRL actors."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e325"))
from overnight import HistoricalStudy, WORLDS, coast, physical_step, recovery_brake, save_complete, successor
from grid_data import park, publish
from profiles import water_and_air

PROJECT = "e329_repeat_transfer"
METHODS = ("neutral", "rule002", "rule012", "first_only", "later_only")
HISTORICAL = ("fit", "check")
DEVELOPMENT = ("early", "late")
LEVELS = np.array([[900, 900], [1000, 1000], [1100, 900]], dtype=int)


def choose(method, nh4, slot):
    if method == "neutral" or (method == "first_only" and slot) or (method == "later_only" and not slot):
        return np.ones(len(nh4), dtype=int)
    if slot == 0:
        if method == "rule012":
            return np.asarray(nh4 > .3, dtype=int)
        return np.zeros(len(nh4), dtype=int)
    return np.where(nh4 <= .3, 0, 2)


def probe():
    # Independently form the three input groups and apply the original three-digit policy table.
    water = np.array([0., .3, np.nextafter(.3,1.), 4.1])
    for slot in range(7):
        groups = np.where(water<=.3, 0, 1 if slot==0 else 2)
        for method, code in (("neutral","111"),("rule002","002"),("rule012","012")):
            expected = np.array(list(code), dtype=int)[groups]
            np.testing.assert_array_equal(choose(method, water, slot), expected)
        common = choose("rule002", water, slot)
        np.testing.assert_array_equal(choose("first_only", water, slot), common if slot==0 else np.ones(4))
        np.testing.assert_array_equal(choose("later_only", water, slot), np.ones(4) if slot==0 else common)
    np.testing.assert_array_equal(LEVELS[[0,1,2]], [[900,900],[1000,1000],[1100,900]])


@torch.no_grad()
def simulate(study, world, dates, method, dev):
    env = study.envs[world]
    env.reset(park.choices.old.all_episodes(dates, 5))
    guard = recovery_brake(study.forecast)
    n = len(env.member)
    unit = np.full(n, 1000)
    steps, commands, chosen, readings = [], [], [], []
    for t in range(95):
        if t < 84 and t%12 == 0:
            nh4 = env.state[:,0].copy()
            readings.append(nh4)
            action = choose(method, nh4, t//12)
            chosen.append(action)
        scale = LEVELS[action, int(t%12 >= 6)] if t < 84 else unit
        steps.append(physical_step(study, env, guard, scale))
        commands.append(scale)
    following = {d:(d if dev and d==dates[-1] else successor(d)) for d in dates}
    tail = coast(study, env, guard, following=following)
    short = np.stack(steps, axis=1)
    all_days = np.repeat(dates, 5)
    long_days = dates[20:-1] if dev else dates
    include = np.isin(all_days, long_days)
    return dict(day=all_days, member=env.member.copy(), chosen=np.stack(chosen,axis=1),
                nh_at=np.stack(readings,axis=1), scale=np.stack(commands,axis=1), short=short,
                long_day=all_days[include], next_day=np.repeat([successor(d) for d in long_days],5),
                tail=tail[include])


def verify(data, method, dates, study, ref):
    days = data["day"]
    np.testing.assert_array_equal(days, np.repeat(dates,5))
    np.testing.assert_array_equal(data["member"], np.tile(np.arange(5), len(dates)))
    assert data["short"].shape==(len(days),95,3) and np.isfinite(data["short"]).all()
    assert data["tail"].shape==(len(data["long_day"]),25,3) and np.isfinite(data["tail"]).all()
    np.testing.assert_array_equal(data["next_day"], [successor(d) for d in data["long_day"]])
    np.testing.assert_array_equal(data["nh_at"][:,0], [study.days[d]["state"][0,0] for d in days])
    for slot in range(7):
        t = 12*slot
        if slot:
            np.testing.assert_array_equal(data["nh_at"][:,slot], data["short"][:,t-1,1])
        ids = choose(method, data["nh_at"][:,slot], slot)
        np.testing.assert_array_equal(ids, data["chosen"][:,slot])
        np.testing.assert_array_equal(data["scale"][:,t:t+12], np.repeat(LEVELS[ids],6,axis=1))
    np.testing.assert_array_equal(data["scale"][:,84:], 1000)
    if ref is not None:
        with np.load(ref) as previous:
            np.testing.assert_array_equal(days,previous["day"])
            np.testing.assert_array_equal(data["member"],previous["member"])
            for j,k in enumerate(("air","nh4","max_do")):
                np.testing.assert_array_equal(data["short"][:,:,j],previous[k][:,:95])
                if previous[k].shape[1]==120:
                    np.testing.assert_array_equal(data["tail"][:,:,j],previous[k][:,95:])


def compare_windows(dest):
    with np.load(dest/"rule002.npz") as selected, np.load(dest/"rule012.npz") as reference:
        low = selected["nh_at"][:,0] <= .3
        np.testing.assert_array_equal(reference["nh_at"][:,0],selected["nh_at"][:,0])
        np.testing.assert_array_equal(selected["short"][low],reference["short"][low])
        long_low = low[np.isin(selected["day"],selected["long_day"])]
        np.testing.assert_array_equal(selected["tail"][long_low],reference["tail"][long_low])
        with np.load(dest/"first_only.npz") as first:
            np.testing.assert_array_equal(first["short"][:,:12],selected["short"][:,:12])
        with np.load(dest/"neutral.npz") as neutral, np.load(dest/"later_only.npz") as later:
            np.testing.assert_array_equal(later["short"][:,:12],neutral["short"][:,:12])
            np.testing.assert_array_equal(reference["short"][~low,:12],neutral["short"][~low,:12])


def horizons(data, dates, dev):
    rows = np.isin(data["day"], dates[20:] if dev else dates)
    long_rows = np.isin(data["day"], data["long_day"])
    np.testing.assert_array_equal(data["day"][long_rows],data["long_day"])
    return {"day":water_and_air(data["short"][rows]).mean(axis=0),
            "total":water_and_air(np.concatenate((data["short"][long_rows],data["tail"]),axis=1)).mean(axis=0)}


def report(root, stages):
    dest = root / PROJECT
    metrics = pd.concat([pd.read_csv(dest / f"s{s}" / f"{stage}.csv") for s in range(10,15)
                         for stage in stages], ignore_index=True)
    assert len(metrics)==5*len(stages)*2*4*2
    assert not metrics.duplicated(["seed","stage","world","method","horizon"]).any()
    by_seed = metrics.groupby(["method","seed","stage"]).passed.all().unstack("stage")[list(stages)]
    by_seed["all_periods"] = by_seed.all(axis=1)
    return metrics, by_seed


def run(root, seed, stage):
    dev = stage in DEVELOPMENT
    if dev and report(root,HISTORICAL)[1].loc["rule002","all_periods"].sum()<4:
        raise ValueError("historical gate failed")
    study = HistoricalStudy(seed,root/PROJECT)
    dates = np.asarray(study.dates[stage])
    rows = []
    with (study.out / ".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for world in WORLDS:
            dest = study.out / stage / world
            dest.mkdir(exist_ok=True, parents=True)
            cell = Path(f"s{seed}") / stage / world
            reference = (root / "e281_flow_memory" / cell / "baseline.npz" if dev else
                         root / "e325_overnight" / cell / "neutral.npz")
            for method in METHODS:
                path = dest / f"{method}.npz"
                ref = reference if method=="neutral" else None
                if not path.exists():
                    data = simulate(study,world,dates,method,dev)
                    verify(data,method,dates,study,ref)
                    publish(path,**data)
                with np.load(path) as f:
                    data = dict(f)
                verify(data,method,dates,study,ref)
                np.testing.assert_array_equal(data["long_day"], np.repeat(dates[20:-1] if dev else dates,5))
                measurements = horizons(data,dates,dev)
                if method=="neutral":
                    base = measurements
                    continue
                for horizon, values in measurements.items():
                    delta = values-base[horizon]
                    pct = -100*delta[0]/base[horizon][0]
                    safe = (delta[1:] <= [0,0,.05]).all()
                    rows.append(dict(seed=seed,stage=stage,world=world,method=method,horizon=horizon,
                                     air=delta[0],nh=delta[1],do=delta[2],mean_nh4=delta[3],saving_pct=pct,
                                     passed=bool(safe and (pct>=.5 if dev else pct>0))))
            compare_windows(dest)
            print(seed,stage,world,"verified",flush=True)
        save_complete(pd.DataFrame(rows), study.out/f"{stage}.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("stage",choices=(*HISTORICAL,*DEVELOPMENT,"historical","development","probe"))
    p.add_argument("--seed",type=int,choices=range(10,15))
    args=p.parse_args()
    probe()
    if args.stage in ("historical","development"):
        stages=HISTORICAL if args.stage=="historical" else DEVELOPMENT
        metrics,verdict=report(args.root,stages)
        out=args.root/PROJECT
        save_complete(metrics,out/f"{args.stage}_metrics.csv")
        save_complete(verdict.reset_index(),out/f"{args.stage}_by_seed.csv")
        print(verdict.groupby("method").sum().to_string())
    elif args.stage!="probe":
        if args.seed is None:
            p.error("--seed required for simulation")
        run(args.root,args.seed,args.stage)
