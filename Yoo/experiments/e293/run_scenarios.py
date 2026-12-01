"""Forecast all one-change schedules with matched historical disturbances and operate the chosen schedule."""
import argparse
import fcntl
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

from scenario_inputs import nearest_dates, opening_observation, scenario_record

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e291"))
from prescribe import DailySchedule, HistoricalStudy, STAGES, WORLDS, evaluate, objective, options, park, publish
from run_stopping import check_path, collect, exercise_code

PROJECT = "e293_initial_state_scenarios"
SIMULATED = ("current_start", "donor_start")
METHODS = SIMULATED + ("archived_cost",)


def library(root, study):
    path = root / "e292_calendar_coverage" / f"s{study.seed}" / "model_all_84.npz"
    with np.load(path) as f:
        model = dict(f)
    dates = model["day"]
    assert len(dates) == 84 and np.all(dates[1:] > dates[:-1])
    donors = {d: dict(opening=opening_observation(study.days[d]), exo=study.days[d]["exo"],
                      frac=study.days[d]["frac"]) for d in dates}
    observed = np.stack([donors[d]["opening"] for d in dates])
    np.testing.assert_array_equal(model["obs"], observed)
    return model, donors


def simulate(planning, world, donors, neighbors, starts, mode, verify=False):
    records = {}
    for q, days in enumerate(neighbors):
        for j, d in enumerate(days):
            donor = donors[d]
            x = starts[q] if mode == "current_start" else donor["opening"]
            records[f"q{q:02d}s{j}"] = scenario_record(x, donor["exo"], donor["frac"])
    labels = list(records)
    env = planning.env_type(records, planning.plants[world])
    local = SimpleNamespace(agent=planning.agent, forecast=planning.forecast, dates={"plan": labels}, envs={world: env})
    episodes = park.choices.old.all_episodes(labels, 5)
    neutral = evaluate(local, env, episodes, "neutral", None)
    data = collect(local, "plan", world, neutral)
    n = len(starts)
    np.testing.assert_array_equal(data["day"], np.repeat(labels, 5))
    np.testing.assert_array_equal(data["member"], np.tile(np.arange(5), len(labels)))
    expected = np.stack([opening_observation(records[label]) for label in labels])
    np.testing.assert_array_equal(data["obs"][0], np.repeat(expected, 5, axis=0))
    effects = options(data["delta"])
    if verify:
        codes = np.full(len(episodes), 11)
        control = DailySchedule("committed_scenario", None, codes)
        trace = evaluate(local, env, episodes, "committed_scenario", None, select_profile=control)
        np.testing.assert_array_equal(check_path(trace, data, neutral, effects), codes)
    return effects.reshape(n, 4, 5, 22, 4), data["volume"].reshape(n, 4, 5)


def plan_one(planning, model, donors, day, opening, neighbors, folder, seed):
    """Plan one morning. The planning context contains no target-day records or active member identifier."""
    indices = np.searchsorted(model["day"], neighbors)
    np.testing.assert_array_equal(model["day"][indices], neighbors)
    costs = {"archived_cost": model["cost"][:, indices].mean(axis=1)}
    volumes = {"archived_cost": model["volume"][:, indices].mean(axis=1)}
    for mode in SIMULATED:
        mode_start = time.perf_counter()
        fresh = True
        parts, baselines = [], []
        for world in WORLDS:
            path = folder / f"{day}_{mode}_{world}.npz"
            if not path.exists():
                before = time.perf_counter()
                delta, volume = simulate(planning, world, donors, neighbors[None], opening[None], mode)
                seconds = time.perf_counter() - before
                publish(path, day=np.array(day), neighbors=neighbors, opening=opening,
                        delta=delta[0], volume=volume[0], seconds=np.array(seconds))
                print(seed, day, mode, world, round(seconds, 2), flush=True)
            else:
                fresh = False
            with np.load(path) as f:
                for key, expected in (("day", day), ("neighbors", neighbors), ("opening", opening)):
                    np.testing.assert_array_equal(f[key], expected)
                parts.append(f["delta"].mean(axis=(0,1)))
                baselines.append(f["volume"].mean())
        costs[mode] = np.stack(parts)
        volumes[mode] = np.array(baselines)
        if fresh:
            code = objective(costs[mode][:,None], volumes[mode][:,None])[0]
            publish(folder/f"{day}_{mode}_timing.npz", code=code,
                    seconds=np.array(time.perf_counter()-mode_start))
    result = {}
    for method in METHODS:
        result[method] = objective(costs[method][:,None], volumes[method][:,None])[0]
        result[method+"_cost"] = costs[method]
        result[method+"_volume"] = volumes[method]
    return result


def plan_stage(study, planning, stage, model, donors):
    days = np.asarray(study.dates[stage], dtype=str)
    starts = np.stack([opening_observation(study.days[d]) for d in days])
    neighbors = np.stack([nearest_dates(d, x, model["day"], model["obs"], model["sd"]) for d,x in zip(days, starts)])
    assert (neighbors != days[:,None]).all()
    if stage != "fit":
        assert (neighbors < days[:,None]).all()
    folder = study.out / "forecasts" / stage
    folder.mkdir(parents=True, exist_ok=True)
    decisions = []
    for day, opening, selected in zip(days, starts, neighbors):
        choice = plan_one(planning, model, donors, day, opening, selected, folder, study.seed)
        publish(folder/f"{day}_choice.npz", day=np.array(day), opening=opening, neighbors=selected, **choice)
        decisions.append(choice)
    payload = dict(day=days, opening=starts, neighbors=neighbors)
    for method in METHODS:
        payload[method] = np.array([v[method] for v in decisions])
        for suffix in ("_cost", "_volume"):
            field = method+suffix
            payload[field] = np.stack([v[field] for v in decisions], axis=1)
    publish(study.out/f"plan_{stage}.npz", **payload)
    return payload


def operate(study, stage, plan):
    episodes = park.choices.old.all_episodes(study.dates[stage], 5)
    for world in WORLDS:
        cell = study.out/stage/world
        cell.mkdir(parents=True, exist_ok=True)
        for method in METHODS:
            path = cell/f"{method}.npz"
            codes = np.repeat(plan[method], 5)
            if not path.exists():
                selector = DailySchedule("committed_scenario", None, codes)
                trace = evaluate(study, study.envs[world], episodes, method, None, select_profile=selector)
                publish(path, **trace, initial=selector.initial, code=selector.codes)
            with np.load(path) as f:
                np.testing.assert_array_equal(f["day"], np.repeat(plan["day"], 5))
                np.testing.assert_array_equal(f["member"], np.tile(np.arange(5), len(plan["day"])))
                np.testing.assert_array_equal(f["initial"], np.repeat(plan["opening"], 5, axis=0))
                np.testing.assert_array_equal(exercise_code(f["profile"]), codes)
                np.testing.assert_array_equal(f["code"], codes)
        print(study.seed, stage, world, "three precommitted controllers operated", flush=True)


def probe(planning, donors, model):
    # Repeated identical neighbors are deliberate only in this numerical fixture.
    # Both arms then build identical openings for all 20 paths, in the same row positions.
    day = model["day"][0]
    neighbors = np.array([[day] * 4])
    opening = np.stack([donors[day]["opening"]])
    a = simulate(planning, "raw", donors, neighbors, opening, "current_start", verify=True)
    b = simulate(planning, "raw", donors, neighbors, opening, "donor_start")
    for first, second in zip(a,b):
        np.testing.assert_array_equal(first, second)
    print("Matched starts reproduce all 22 candidate costs; independent closed-loop schedule verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seed", type=int, choices=range(10,15))
    p.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    p.add_argument("--probe", action="store_true")
    args = p.parse_args()
    study = HistoricalStudy(args.seed, args.root/PROJECT)
    model, donors = library(args.root, study)
    planning = SimpleNamespace(agent=study.agent, forecast=study.forecast, plants=study.plants,
                               env_type=type(study.envs[WORLDS[0]]))
    with (study.out/".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.probe:
            probe(planning, donors, model)
        else:
            for stage in args.stages:
                operate(study, stage, plan_stage(study, planning, stage, model, donors))
