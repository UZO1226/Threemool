"""Keep the previous pulse's measured NH4 as the release condition for the next day's request."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e327"))
from consecutive import (HistoricalStudy, METRICS, PROJECT as PARENT, STAGES, WORLDS, calendar_windows,
                         load_plans, pair_rollout, publish, save_complete, water_and_air)

PROJECT = "e328_previous_nh4"
METHODS = ("memory", "current", "both", "cooldown", "same_count")


class PreviousPulse:
    def __init__(self, size):
        self.nh4 = np.full(size, np.nan, dtype=np.float32)

    def observe_first(self, request, sensors):
        mask = request > 0
        assert np.isnan(self.nh4[mask]).all()
        self.nh4[mask] = sensors[mask, 0]

    def screen_second(self, request, sensors):
        nh4 = sensors[:, 0]
        oxygen = sensors[:, 2:5].max(axis=1)
        recovered = (nh4 <= 4) & (oxygen <= 2) & (nh4 <= self.nh4)
        return np.where(np.isnan(self.nh4) | recovered, request, 0)


def check_decisions():
    gate = PreviousPulse(5)
    obs = np.zeros((5, 11), np.float32)
    obs[:, 0] = [1, 3, 4, 5, 5]
    gate.observe_first(np.array([0, 1, 1, 1, 1]), obs)
    obs[:, 0] = [7, 3, 4.01, 4, 4]
    obs[3, 4] = 2.01
    np.testing.assert_array_equal(gate.screen_second(np.full(5, 13), obs), [13, 13, 0, 0, 13])
    obs[1, 0] = 3.01
    assert gate.screen_second(np.full(5, 1), obs)[1] == 0


def controls(study, withheld, both):
    first, second = both["code1"], both["code2"]
    paired = (first > 0) & (second > 0)
    alone = (first == 0) & (second > 0)
    r = np.arange(len(first))
    first_step = 6*((first-1)//3)
    next_step = 96 + 6*((second-1)//3)
    water = withheld["values"]
    initial = np.array([study.days[d]["state"][0,0] for d in withheld["day"]])
    anchor = np.where(first_step > 0, water[r, np.maximum(first_step-1,0), 1], initial).astype(np.float32)
    current = water[r, next_step-1, 1:].astype(np.float32)
    for i in r[second > 0]:
        np.testing.assert_array_equal(water[i,:next_step[i]], both["values"][i,:next_step[i]])
    ok = (current[:,0] <= 4) & (current[:,1] <= 2)
    memory = alone | (paired & ok & (current[:,0] <= anchor))
    p = memory[paired].mean() if paired.any() else 0.
    return dict(memory=memory, current=alone | (paired & ok), both=second>0, cooldown=alone,
                same_count=alone.astype(float) + paired*p)


def run(root, seed, stage):
    study = HistoricalStudy(seed, root / PROJECT)
    calendar_windows(study, (stage,))
    dates = np.asarray(study.dates[stage])
    plans = load_plans(root, seed, stage, dates)
    rows, choices = [], []
    with (study.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for world in WORLDS:
            parent = root / PARENT / f"s{seed}" / stage / world
            dest = study.out / stage / world
            dest.mkdir(parents=True, exist_ok=True)
            arm = {}
            for code in ("00", "10", "11"):
                with np.load(parent / f"arm{code}.npz") as f:
                    arm[code] = dict(f)
            withhold, both = arm["10"], arm["11"]
            for archive in arm.values():
                np.testing.assert_array_equal(archive["day"], np.repeat(dates, 5))
                np.testing.assert_array_equal(archive["member"], np.tile(np.arange(5), len(dates)))
            masks = controls(study, withhold, both)
            direct = dest / "memory.npz"
            if not direct.exists():
                memory = PreviousPulse(len(both["day"]))
                data = pair_rollout(study, world, dates, plans, True, True, memory=memory)
                publish(direct, **data)
            with np.load(direct) as f:
                for key in ("day","member","code1"):
                    np.testing.assert_array_equal(f[key], both[key])
                accepted = masks["memory"]
                np.testing.assert_array_equal(f["code2"], np.where(accepted,both["code2"],0))
                expected = np.where(accepted[:,None,None], both["values"], withhold["values"])
                np.testing.assert_array_equal(f["values"], expected)
                direct_cost = water_and_air(f["values"])
            costs = {name:water_and_air(x["values"]) for name,x in arm.items()}
            base = costs["00"].mean(axis=0)
            for name, mask in masks.items():
                weight = mask[:,None]
                outcomes = weight*costs["11"] + (1-weight)*costs["10"]
                if name == "memory":
                    np.testing.assert_array_equal(outcomes, direct_cost)
                delta = outcomes.mean(axis=0)-base
                saving = -100*delta[0]/base[0]
                safe = (delta[1:] <= [0,0,.05]).all()
                rows.append(dict(seed=seed, stage=stage, world=world, method=name, **dict(zip(METRICS,delta)),
                                 saving_pct=saving, positive=bool(safe and saving>0), half=bool(safe and saving>=.5)))
            np.testing.assert_allclose(masks["same_count"].sum(), masks["memory"].sum(), atol=1e-12, rtol=0)
            choices.append(pd.DataFrame(dict(seed=seed, stage=stage, world=world, day=both["day"],
                                member=both["member"], first=both["code1"], proposed=both["code2"], **masks)))
            print(seed, stage, world, "exact physical replay", flush=True)
        save_complete(pd.DataFrame(rows), study.out / f"{stage}_metrics.csv")
        save_complete(pd.concat(choices, ignore_index=True), study.out / f"{stage}_choices.csv")


def report(root):
    dest = root / PROJECT
    for filename in ("metrics","choices"):
        tables = [pd.read_csv(dest / f"s{seed}" / f"{stage}_{filename}.csv")
                  for seed in range(10,15) for stage in STAGES]
        table = pd.concat(tables, ignore_index=True)
        assert len(table) == (100 if filename=="metrics" else 1200)
        save_complete(table, dest / f"{filename}.csv")
        if filename=="metrics":
            passes = table.groupby(["method","seed"])[["positive","half"]].all().reset_index()
            save_complete(passes, dest / "by_seed.csv")
            print(passes.groupby("method")[["positive","half"]].sum().to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=(*STAGES,"report"))
    p.add_argument("--seed", type=int, choices=range(10,15))
    args = p.parse_args()
    check_decisions()
    if args.stage == "report":
        report(args.root)
    elif args.seed is None:
        p.error("--seed is required for simulation")
    else:
        run(args.root, args.seed, args.stage)
