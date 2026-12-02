"""Verify online decisions, common neutral prefixes and realized daily outcomes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from inflow_update import (ALLOWED, CHANNELS, METHODS, PARENT, PROJECT, STAGES, WORLDS,
                           HistoricalStudy, InflowSchedule, archived_inflow, await_path, decide, donor_weights,
                           evaluate, morning, park)
from profile_results import report, save_complete
from remaining_schedules import compare as compare_opportunities
from run_common import read_tables
from run_stopping import baseline, check_path, options
from verify_common import choose
from verify_physical import verify

SOURCES = {**dict.fromkeys(METHODS, PROJECT), "current_start": PARENT}


def probe(root):
    history_signal = np.array([[[0., 1., 2.], [1., 0., 2.], [2., 1., 2.], [3., 1., 2.]]])
    observed = np.array([[0., 1., 2.]])
    scale = np.ones((1, 3))
    weights = donor_weights(observed, history_signal, scale)
    assert weights.argmax() == 0 and weights.min() < .25
    permutation = [2, 1, 3, 0]
    np.testing.assert_allclose(donor_weights(observed, history_signal[:, permutation], scale), weights[:, permutation])
    units = [1000, 10, 50]
    np.testing.assert_allclose(donor_weights(observed*units, history_signal*units, scale*units), weights)
    np.testing.assert_array_equal(donor_weights(observed, np.repeat(observed[:, None], 4, axis=1), scale),
                                  np.full((1, 4), .25))
    # The excluded first slot offers the largest saving. Among valid options the new signal changes the winner.
    effects = np.zeros((1, 2, 4, 5, 22, 4))
    effects[..., 1, 0] = 100
    effects[..., 4, 0] = 1
    effects[:, :, 0, :, 5, 0] = 3
    volume = np.full((1, 2, 4, 5), 1000.)
    assert decide(effects, volume, np.full((1, 4), .25)).item() == 4
    assert decide(effects, volume, weights).item() == 5
    effects[:, 1, :, :, 5, 1] = 15
    assert decide(effects, volume, weights).item() == 4
    study = HistoricalStudy(10, root / PROJECT)
    day = study.dates["fit"][0]
    with np.load(root / "e292_calendar_coverage/s10/model_all_84.npz") as model:
        donors = {d: np.stack([archived_inflow(study.days[d], t) for t in (0, 12)]) for d in model["day"]}
        data = morning(root, 10, [day], "fit", model, donors, False)
    fixture = {k: np.copy(x) for k, x in study.days[day].items()}
    other = study.days[study.dates["fit"][1]]
    for key in ("exo", "frac", "air", "zone", "state"):
        fixture[key][13:] = other[key][13:]
    env = study.envs["raw"]
    alternate = type(env)({day: fixture}, study.plants["raw"])
    episodes = park.choices.old.all_episodes([day], 5)
    neutral = evaluate(study, env, episodes, "neutral", None, limit=13)
    for method in METHODS:
        first = InflowSchedule(method, data)
        second = InflowSchedule(method, data)
        a = evaluate(study, env, episodes, method, None, limit=13, select_profile=first)
        b = evaluate(study, alternate, episodes, method, None, limit=13, select_profile=second)
        for key in ("air", "nh4", "max_do"):
            np.testing.assert_array_equal(a[key][:, :12], neutral[key][:, :12])
            np.testing.assert_array_equal(a[key], b[key])
        for key in ("codes", "weights", "inflow"):
            np.testing.assert_array_equal(getattr(first, key), getattr(second, key))
        assert np.isin(first.codes, ALLOWED).all()
    print("Weight fixtures, three real neutral prefixes and invariance to changed futures verified", flush=True)


def audit_day(model, archived, parent, day, method, measured):
    with np.load(parent / f"{day}_current_start_raw.npz") as f:
        opening = f["opening"]
    order = sorted((i for i, d in enumerate(model["day"]) if d != day),
                   key=lambda i: (sum(((model["obs"][i] - opening) / model["sd"])**2), model["day"][i]))
    donors = model["day"][order[:4]]
    scale_data = model["obs"][model["day"] != day][:, CHANNELS]
    scales = np.array([col.std() if np.ptp(col) else 1. for col in scale_data.T])
    if method == "uniform_late":
        weights = np.full(4, .25)
    else:
        update = method == "updated_inflow"
        observed = measured if update else opening[CHANNELS].astype(float)
        target_step = 12 if update else 0
        distance = np.array([sum(((float(x) - float(y)) / sd)**2 for x, y, sd in
                                zip(observed, archived_inflow(archived[d], target_step), scales)) for d in donors])
        mass = np.exp((min(distance) - distance) / 2)
        weights = mass / sum(mass)
    effects, volumes = [], []
    for world in WORLDS:
        with np.load(parent / f"{day}_current_start_{world}.npz") as f:
            np.testing.assert_array_equal(f["neighbors"], donors)
            effects.append((f["delta"] * (4 * weights[:, None, None, None])).reshape(20,22,4).mean(axis=0))
            volumes.append(np.average(f["volume"].mean(axis=1), weights=weights))
    cost = np.stack(effects)[:, None]
    index = choose(cost[:, :, ALLOWED], np.array(volumes)[:, None], [0], False)
    code = ALLOWED[index]
    if method == "uniform_late":
        full_code = choose(cost, np.array(volumes)[:, None], [0], False)
        if full_code in ALLOWED:
            assert code == full_code
        with np.load(parent / f"{day}_choice.npz") as full:
            assert full["current_start"] == full_code
    return weights, code


def score(root, seed, stages, wait):
    out = root / PROJECT / f"s{seed}"
    parent = root / PARENT / f"s{seed}"
    prep = root / "e139/main/prefix108/prepared/data.pkl"
    _, archived = park.choices.folds.load_days(prep)
    records = []
    with np.load(root / "e292_calendar_coverage" / f"s{seed}" / "model_all_84.npz") as model:
        for stage in stages:
            await_path(parent / stage / "refit/current_start.npz", wait)
            tables = read_tables(root, seed, stage, False)
            dates = np.unique(tables[0]["day"])
            parent_forecasts = parent / "forecasts" / stage
            stage_codes = {}
            for world, table in zip(WORLDS, tables):
                base = baseline(root, seed, stage, world)
                opts = options(table["delta"])
                for method in METHODS:
                    with np.load(out / stage / world / f"{method}.npz") as trace:
                        codes = check_path(trace, table, base, opts)
                        np.testing.assert_array_equal(trace["code"], codes)
                        np.testing.assert_array_equal(codes, np.repeat(codes[::5], 5))
                        np.testing.assert_array_equal(trace["initial"], table["obs"][0])
                        assert np.isin(codes, ALLOWED).all()
                        for key in ("air", "nh4", "max_do", "scale"):
                            if key in base:
                                np.testing.assert_array_equal(trace[key][:, :12], base[key][:, :12])
                        np.testing.assert_array_equal(trace["scale"][:, :12], np.full((len(codes),12),1000))
                        measured = table["obs"][1][:, CHANNELS]
                        np.testing.assert_array_equal(measured, np.repeat(trace["inflow"], 5, axis=0))
                        if world == WORLDS[0]:
                            stage_codes[method] = codes[::5].copy()
                            for i, day in enumerate(dates):
                                w, code = audit_day(model, archived, parent_forecasts, day, method, measured[5*i])
                                np.testing.assert_allclose(w, trace["weights"][i], atol=1e-13, rtol=0)
                                assert code == codes[5*i], (day, method, code, codes[5*i])
                                records.append(dict(seed=seed, stage=stage, day=day, method=method, code=int(code),
                                                    effective_paths=1 / sum(w*w)))
                        else:
                            np.testing.assert_array_equal(stage_codes[method], codes[::5])
            compare_opportunities(root, seed, stage, tables)
    if tuple(stages) == tuple(STAGES):
        save_complete(pd.DataFrame(records), out / "choices.csv")
    report(root, [seed], stages, WORLDS, PROJECT, SOURCES)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10,15))
    p.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    p.add_argument("--wait", action="store_true")
    p.add_argument("--probe", action="store_true")
    args = p.parse_args()
    if args.probe:
        probe(args.root)
    else:
        seeds = [args.seed] if args.seed is not None else list(range(10,15))
        for seed in seeds:
            score(args.root, seed, args.stages, args.wait)
        if args.seed is None and tuple(args.stages) == tuple(STAGES):
            rows = pd.concat([pd.read_csv(args.root / PROJECT / f"s{s}" / "choices.csv") for s in seeds])
            save_complete(rows, args.root / PROJECT / "choices.csv")
            report(args.root, seeds, STAGES, WORLDS, PROJECT, SOURCES)
            opportunities = pd.concat([pd.read_csv(args.root / PROJECT / f"s{s}" / f"opportunity_{t}.csv")
                                       for s in seeds for t in STAGES])
            save_complete(opportunities, args.root / PROJECT / "opportunities.csv")
            verify(args.root, seeds, ("e295",))
