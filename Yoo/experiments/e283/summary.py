"""Pair daily supply and water outcomes and audit the controller's online reference."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from feedback import ARMS, EXPERIMENTS, OBSERVER_SHA, STAGES, WORLDS
sys.path.insert(0, str(EXPERIMENTS))
from e281.report import daily, passed, verdict
from head import save_complete


def check_decisions(trace, method):
    observed = trace["nh4"].astype(np.float32)
    oxygen = trace["max_do"].astype(np.float32)
    costs = np.stack([(observed > 4).astype(float) - (trace["estimated_nh4"] > 4),
                      (oxygen > 2).astype(float) - (trace["estimated_do"] > 2),
                      observed.astype(float) - trace["estimated_nh4"].astype(float)], axis=2)
    if method == "cumulative":
        costs = np.cumsum(costs, axis=1)
        count = np.arange(1, costs.shape[1] + 1)
    else:
        count = 1
    allow = (costs[:, :, :2] <= 0).all(axis=2) & (costs[:, :, 2] <= .05 * count)
    assert trace["allowed"][:, 0].all()
    np.testing.assert_array_equal(trace["allowed"][:, 1:], allow[:, :-1])


def load_file(path, n):
    with np.load(path) as src:
        trace = dict(src)
    for k in ("air", "nh4", "max_do"):
        assert trace[k].shape == (n, 95) and np.isfinite(trace[k]).all()
    return trace


def stage_report(results, seed, stage, world):
    name = Path(f"s{seed}") / stage / world
    controls = results / "e281_flow_memory" / name
    feedback = results / "e283_water_feedback" / name
    dev = stage in ("early", "late")
    n = 200 if dev else 60
    before = load_file(controls / "baseline.npz", n)
    dates = np.unique(before["day"])
    assert dates.size == n // 5
    if dev:
        dates = dates[20:]
        boundaries = ("2021-09-11", "2021-09-30") if stage == "early" else ("2021-10-21", "2021-11-09")
        assert tuple(dates[[0, -1]]) == boundaries
    keep = np.isin(before["day"], dates)
    base = daily(before, dates)
    paired, records = [], []
    for method in ("executed", *ARMS):
        folder = controls if method == "executed" else feedback
        trace = load_file(folder / f"{method}.npz", n)
        for key in ("day", "member"):
            np.testing.assert_array_equal(before[key], trace[key])
        label = dict(seed=seed, stage=stage, world=world, method=method)
        diff = daily(trace, dates) - base
        paired.append(diff.assign(**label, base_air=base.air).reset_index())
        change = diff.mean()
        saving = -100 * change.air / base.air.mean()
        basic, strong = passed(saving, change.nh, change["do"], change.mean_nh4, .5 if dev else 0)
        row = dict(**label, **change.to_dict(), saving_pct=saving, basic=basic, strong=strong)
        if method in ARMS:
            assert trace["observer_sha"].item() == OBSERVER_SHA
            for k in ("estimated_nh4", "estimated_do", "reference_air", "allowed"):
                assert trace[k].shape == (n, 95) and np.isfinite(trace[k]).all()
            check_decisions(trace, method)
            nh, oxygen = trace["estimated_nh4"][keep], trace["estimated_do"][keep]
            row.update(allowed_pct=100 * trace["allowed"][keep].mean(),
                       ref_nh4_mae_mg_l=np.abs(nh - before["nh4"][keep]).mean(),
                       ref_nh4_mismatch_pct=100 * ((nh > 4) != (before["nh4"][keep] > 4)).mean(),
                       ref_do_mismatch_pct=100 * ((oxygen > 2) != (before["max_do"][keep] > 2)).mean())
        records.append(row)
    return records, paired


def report(results, seeds, stages, worlds):
    metrics, days = [], []
    for seed in seeds:
        for stage in stages:
            for world in worlds:
                records, frames = stage_report(results, seed, stage, world)
                metrics.extend(records)
                days.extend(frames)
    frame = pd.DataFrame(metrics)
    assert not frame.duplicated(["seed", "stage", "world", "method"]).any()
    if len(stages) < 4 or len(worlds) < 2:
        print(frame.to_csv(index=False), end="")
        return
    out = results / "e283_water_feedback"
    if len(seeds) == 1:
        out = out / f"s{seeds[0]}"
    decision = verdict(frame)
    for name, table in (("metrics", frame), ("daily", pd.concat(days)), ("verdict", decision)):
        save_complete(table, out / f"{name}.csv")
    print(decision.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10, 15))
    parser.add_argument("--stage", choices=STAGES)
    parser.add_argument("--world", choices=WORLDS)
    args = parser.parse_args()
    report(args.results, [args.seed] if args.seed else range(10, 15),
           [args.stage] if args.stage else STAGES, [args.world] if args.world else WORLDS)
