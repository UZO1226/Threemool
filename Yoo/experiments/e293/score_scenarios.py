"""Audit forecast-based schedule selection before comparing it with the measured target-day paths."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_scenarios import METHODS, PROJECT, SIMULATED, STAGES, WORLDS
from profile_results import report, save_complete
from run_common import read_tables
from run_stopping import baseline, check_path, options
from verify_common import choose
from verify_physical import verify as verify_physical


def audit_plan(folder, stage, model, plan):
    dates = plan["day"]
    history = model["day"]
    timing = []
    source = folder / "forecasts" / stage
    for i, (day, opening) in enumerate(zip(dates, plan["opening"])):
        eligible = [k for k, d in enumerate(history) if d != day]
        def distance(k):
            dx = (model["obs"][k].astype(float) - opening.astype(float)) / model["sd"]
            return (sum(v*v for v in dx), history[k])
        indices = sorted(eligible, key=distance)[:4]
        np.testing.assert_array_equal(plan["neighbors"][i], history[indices])
        for method in METHODS:
            water_costs, air_volumes = [], []
            with np.load(source/f"{day}_choice.npz") as saved:
                np.testing.assert_array_equal(saved[method], plan[method][i])
            for j, world in enumerate(WORLDS):
                if method == "archived_cost":
                    water_costs.append(model["cost"][j, indices].mean(axis=0))
                    air_volumes.append(model["volume"][j, indices].mean())
                    continue
                with np.load(source/f"{day}_{method}_{world}.npz") as f:
                    np.testing.assert_array_equal(f["neighbors"], history[indices])
                    np.testing.assert_array_equal(f["opening"], opening)
                    outcomes = f["delta"].reshape(20, 22, 4)
                    volumes = f["volume"].reshape(20)
                    assert np.isfinite(outcomes).all() and (volumes > 0).all()
                    np.testing.assert_array_equal(outcomes[:,0], np.zeros((20,4)))
                    water_costs.append(sum(outcomes)/len(outcomes))
                    air_volumes.append(sum(volumes)/len(volumes))
            cost = np.stack(water_costs)
            volume = np.asarray(air_volumes)
            np.testing.assert_allclose(cost, plan[method+"_cost"][:,i], atol=1e-9, rtol=0.)
            np.testing.assert_allclose(volume, plan[method+"_volume"][:,i], atol=1e-9, rtol=0.)
            code = choose(cost[:,None], volume[:,None], [0], False)
            assert code == plan[method][i]
            timing_path = source/f"{day}_{method}_timing.npz"
            if method in SIMULATED and timing_path.exists():
                with np.load(timing_path) as f:
                    assert f["code"].item() == code and f["seconds"].item() > 0
                    timing.append(dict(stage=stage, day=day, method=method, seconds=f["seconds"].item()))
    return timing


def score(root, seed, stages):
    folder = root/PROJECT/f"s{seed}"
    parent = root/"e292_calendar_coverage"/f"s{seed}"
    with np.load(parent/"model_all_84.npz") as data:
        model = dict(data)
    comparisons, timings = [], []
    for stage in stages:
        with np.load(folder/f"plan_{stage}.npz") as data:
            plan = dict(data)
        dates = plan["day"]
        timings.extend(audit_plan(folder, stage, model, plan))
        selected = slice(-20,None) if stage in ("early","late") else slice(None)
        for method in METHODS:
            codes = plan[method][selected]
            comparisons.append(dict(seed=seed, stage=stage, method=method, dates=len(codes),
                                    active=int((codes != 0).sum()),
                                    different_donor=int((codes != plan["donor_start"][selected]).sum()),
                                    different_archived=int((codes != plan["archived_cost"][selected]).sum())))
        for world, table in zip(WORLDS, read_tables(root, seed, stage, False)):
            neutral = baseline(root, seed, stage, world)
            choices = options(table["delta"])
            index = np.searchsorted(dates, table["day"])
            np.testing.assert_array_equal(dates[index], table["day"])
            for method in METHODS:
                with np.load(folder/stage/world/f"{method}.npz") as run:
                    actual = check_path(run, table, neutral, choices)
                    np.testing.assert_array_equal(actual, plan[method][index])
                    np.testing.assert_array_equal(run["initial"], plan["opening"][index])
                    if method == "archived_cost" and stage != "fit":
                        with np.load(parent/stage/world/"all_84.npz") as previous:
                            assert set(run.files) == set(previous.files)
                            for key in previous.files:
                                np.testing.assert_array_equal(previous[key], run[key])
    if tuple(stages) == tuple(STAGES):
        save_complete(pd.DataFrame(comparisons), folder/"schedule_comparison.csv")
        save_complete(pd.DataFrame(timings, columns=["stage","day","method","seconds"]).assign(seed=seed),
                      folder/"planning_time.csv")
    report(root, [seed], stages, WORLDS, PROJECT, dict.fromkeys(METHODS, PROJECT))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10,15))
    p.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    args = p.parse_args()
    seeds = [args.seed] if args.seed is not None else list(range(10,15))
    for seed in seeds:
        score(args.root, seed, args.stages)
    if args.seed is None and tuple(args.stages) == tuple(STAGES):
        for name in ("schedule_comparison", "planning_time"):
            combined = pd.concat([pd.read_csv(args.root/PROJECT/f"s{s}"/f"{name}.csv") for s in seeds])
            save_complete(combined, args.root/PROJECT/f"{name}.csv")
        report(args.root, seeds, STAGES, WORLDS, PROJECT, dict.fromkeys(METHODS, PROJECT))
        verify_physical(args.root, seeds, ("e293",))
