"""Measure carryover when a fixed aeration rule is enabled on either or both consecutive days."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "e325"))
from overnight import HistoricalStudy, WORLDS, calendar_windows, continue_env, successor
from control import GRIDS, Plan, Rule, Selector, inputs, replay
from grid_data import STEPS, factor, physical_step, publish, recovery_brake, rollout
from profiles import water_and_air
from summary import save_complete

PROJECT = "e327_consecutive"
STAGES = ("fit", "check")
KEYS = ("air", "nh4", "max_do")
METRICS = ("air", "nh", "do", "mean_nh4")


def load_plans(root, seed, stage, dates):
    archive = root / "e324_interleaved_starts" / f"s{seed}" / f"rules_{stage}.npz"
    with np.load(archive) as stored:
        np.testing.assert_array_equal(stored["day"], dates)
        days = stored["training_days"]
        pairs = np.column_stack((dates, [successor(d) for d in dates]))
        if stage == "fit":
            np.testing.assert_array_equal(days.reshape(12, 7)[:, :2], pairs)
        else:
            assert (pairs > days[-1]).all()
        plans = []
        for row in stored["interleaved"]:
            grid, fixed, start, high, profile = map(int, row[:5])
            threshold = tuple(row[5:5 + len(GRIDS[grid])])
            plan = Plan(grid, Rule(fixed, start, bool(high), profile, threshold))
            np.testing.assert_array_equal(row, plan.encode())
            plans.append(plan)
    return plans


@torch.no_grad()
def pair_rollout(study, world, dates, plans, first_enabled, second_enabled, *, memory=None):
    guard = recovery_brake(study.forecast)
    def off(slot, sensors):
        return np.zeros(len(sensors), int)

    first_decision = Selector(plans) if first_enabled else off
    def remember(slot, sensors):
        order = first_decision(slot, sensors)
        if memory is not None:
            memory.observe_first(np.repeat(order, 5), study.envs[world].obs())
        return order

    first = rollout(study, world, dates, remember, guard=guard)
    env = continue_env(study.envs[world], study.days)
    for key in ("exo", "frac"):
        remaining = np.stack([study.days[successor(d)][key][25:] for d, _ in env.episodes])
        env.x[key] = np.concatenate((env.x[key], remaining), axis=1)
        assert env.x[key].shape[1] == 192
    env.T = 191
    next_dates = [successor(d) for d in dates]
    reads = inputs(study, next_dates)
    decision = Selector(plans) if second_enabled else off
    codes = np.zeros(len(env.member), int)
    extra = [physical_step(study, env, guard, np.full(len(codes), 1000))]
    assert env.t == 96
    for step in range(95):
        if step in STEPS:
            sensors = env.obs()[:, [5, 9]]
            np.testing.assert_array_equal(sensors, np.repeat(reads[:, step // 6], 5, axis=0))
            order = np.repeat(decision(step // 6, sensors[::5]), 5)
            if memory is not None:
                order = memory.screen_second(order, env.obs())
            assert not (codes[order > 0] > 0).any()
            codes[order > 0] = order[order > 0]
        extra.append(physical_step(study, env, guard, factor(codes, step)))
    assert env.t == env.T
    expected = replay(plans, reads) if second_enabled else np.zeros(len(dates), int)
    proposed = np.repeat(expected, 5)
    if memory is None:
        np.testing.assert_array_equal(codes, proposed)
    else:
        assert ((codes == 0) | (codes == proposed)).all()
    volume = np.concatenate((np.stack([first[k] for k in KEYS], axis=2),
                             np.stack(extra, axis=1)), axis=1)
    return dict(day=first["day"], member=first["member"], code1=first["code"], code2=codes,
                values=volume)


def verify(root, seed, stage, world, dates, a, b, data):
    name = "interleaved" if a else "neutral"
    old = root / "e325_overnight" / f"s{seed}" / stage / world / (name + ".npz")
    with np.load(old) as ref:
        for key in ("day", "member"):
            np.testing.assert_array_equal(data[key], ref[key])
        np.testing.assert_array_equal(data["code1"], ref["code"])
        prefix = 95 if b else 120
        for j, key in enumerate(KEYS):
            np.testing.assert_array_equal(data["values"][:, :prefix, j], ref[key][:, :prefix])
    np.testing.assert_array_equal(data["day"], np.repeat(dates, 5))
    assert data["values"].shape == (len(dates)*5, 191, 3) and np.isfinite(data["values"]).all()


def run(root, seed, stage):
    study = HistoricalStudy(seed, root / PROJECT)
    calendar_windows(study, (stage,))
    dates = np.asarray(study.dates[stage])
    plans = load_plans(root, seed, stage, dates)
    with (study.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for world in WORLDS:
            dest = study.out / stage / world
            dest.mkdir(parents=True, exist_ok=True)
            for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
                path = dest / f"arm{a}{b}.npz"
                if not path.exists():
                    data = pair_rollout(study, world, dates, plans, a, b)
                    verify(root, seed, stage, world, dates, a, b, data)
                    publish(path, **data)
                with np.load(path) as stored:
                    verify(root, seed, stage, world, dates, a, b, stored)
            print(seed, stage, world, "four arms verified", flush=True)


def report(root):
    out = root / PROJECT
    rows, choices = [], []
    for seed in range(10, 15):
        for stage in STAGES:
            for world in WORLDS:
                dest = out / f"s{seed}" / stage / world
                arms = {}
                for name in ("00", "01", "10", "11"):
                    with np.load(dest / f"arm{name}.npz") as f:
                        arms[name] = dict(f)
                full = arms["11"]
                one, two = full["code1"], full["code2"]
                for name, data in arms.items():
                    np.testing.assert_array_equal(data["code1"], int(name[0])*one)
                    np.testing.assert_array_equal(data["code2"], int(name[1])*two)
                    for k in ("member", "day"):
                        np.testing.assert_array_equal(data[k], full[k])
                for name, data in arms.items():
                    # The bridge is identical before the next day can issue any order.
                    np.testing.assert_array_equal(data["values"][:, :96], arms[name[0]+"0"]["values"][:, :96])
                for i, code in enumerate(two):
                    prefix = 96 + 6*((code-1)//3) if code else 191
                    for first_enabled in ("0", "1"):
                        untreated = arms[first_enabled+"0"]["values"][i, :prefix]
                        treated = arms[first_enabled+"1"]["values"][i, :prefix]
                        np.testing.assert_array_equal(untreated, treated)
                for mask, names in ((one == 0, ("11","01","10","00")), (two == 0, ("11","10","01","00"))):
                    for x, y in zip(names[::2], names[1::2]):
                        np.testing.assert_array_equal(arms[x]["values"][mask], arms[y]["values"][mask])
                for key in ("day", "code1", "code2"):
                    np.testing.assert_array_equal(full[key], np.repeat(full[key][::5], 5))
                calendar = pd.DataFrame(dict(day=full["day"][::5], first=one[::5], second=two[::5]))
                if world == WORLDS[0]:
                    anchor = calendar
                    choices.append(calendar.assign(seed=seed, stage=stage))
                else:
                    pd.testing.assert_frame_equal(calendar, anchor)
                y = {name:water_and_air(data["values"]).mean(axis=0) for name,data in arms.items()}
                base = y["00"]
                effects = {name:value-base for name, value in y.items()}
                effects["additive"] = effects["10"] + effects["01"]
                effects["interaction"] = effects["11"] - effects["additive"]
                for name, delta in effects.items():
                    saving = -100*delta[0]/base[0]
                    good = (delta[1:] <= [0, 0, .05]).all()
                    rows.append(dict(seed=seed, stage=stage, world=world, arm=name, **dict(zip(METRICS,delta)),
                                     saving_pct=saving, water=bool(good) if name!="interaction" else None,
                                     positive=bool(good and saving>0) if name!="interaction" else None))
    frame = pd.DataFrame(rows)
    assert len(frame)==120
    save_complete(frame, out / "physical.csv")
    save_complete(pd.concat(choices, ignore_index=True), out / "daily.csv")
    paired = frame[frame.arm.isin(["11","additive"])].pivot(index=["seed","stage","world"],columns="arm",values="positive")
    columns = ["seed", "stage", "world"]
    actual = frame[frame.arm=="11"].set_index(columns)
    additive = frame[frame.arm=="additive"].set_index(columns)
    comparison = pd.DataFrame(index=actual.index)
    for name, limits in (("actual", actual), ("additive", additive)):
        comparison[name] = limits.positive.astype(bool)
        comparison[name+"_air"] = limits.saving_pct > 0
        comparison[name+"_nh"] = limits.nh <= 0
        comparison[name+"_do"] = limits["do"] <= 0
        comparison[name+"_mean_nh4"] = limits.mean_nh4 <= .05
    comparison["flipped"] = comparison.actual != comparison.additive
    save_complete(comparison.reset_index(), out / "paired.csv")
    by_seed = paired.groupby("seed").all()
    save_complete(by_seed.reset_index(), out / "by_seed.csv")
    print(paired.value_counts().to_string())
    print(by_seed.sum().to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=(*STAGES, "report"))
    p.add_argument("--seed", type=int, choices=range(10,15))
    args = p.parse_args()
    if args.stage == "report":
        report(args.root)
    elif args.seed is None:
        p.error("--seed is required for simulation")
    else:
        run(args.root, args.seed, args.stage)
