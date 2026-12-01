"""Audit each decision and measure paired daily water quality and supplied air."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from prospective import EXPERIMENTS, METHODS, OBSERVER_SHA, STAGES, WORLDS
sys.path.insert(0, str(EXPERIMENTS))
from e283.summary import check_decisions, daily, load_file, passed, save_complete, verdict


def audit(trace, method, keep):
    expected_shape = trace["air"].shape
    for name in ("eligible", "extra_hold", "allowed", "estimated_nh4", "estimated_do",
                 "cut_air", "hold_air", "reference_air"):
        assert trace[name].shape == expected_shape and np.isfinite(trace[name]).all()
    for name in ("cut_excess", "hold_excess"):
        assert trace[name].shape == (*expected_shape, 3)
        assert np.isfinite(trace[name]).all() and (trace[name] >= 0).all()
    assert trace["observer_sha"].item() == OBSERVER_SHA
    check_decisions(dict(trace, allowed=trace["eligible"]), "cumulative")
    movable = trace["cut_air"] != trace["hold_air"]
    opportunity = trace["eligible"] & movable
    cut, hold = trace["cut_excess"], trace["hold_excess"]
    extra = opportunity & (cut.max(axis=2) > 0)
    if method == "paired":
        improvement = cut - hold
        extra &= (improvement.min(axis=2) >= 0) & (improvement.max(axis=2) > 0)
    np.testing.assert_array_equal(trace["extra_hold"], extra)
    chosen = trace["eligible"] & ~extra
    np.testing.assert_array_equal(trace["allowed"], chosen)
    np.testing.assert_array_equal(trace["air"], np.where(chosen, trace["cut_air"], trace["hold_air"]))
    return dict(opportunities=opportunity[keep].sum(), extra_holds=extra[keep].sum(),
                extra_hold_pct=100*extra[keep].mean(), transitions=extra[keep].size)


def stage_report(results, seed, stage, world):
    part = Path(f"s{seed}") / stage / world
    dev = stage in ("early", "late")
    size = 200 if dev else 60
    baseline = load_file(results/"e281_flow_memory"/part/"baseline.npz", size)
    dates = np.unique(baseline["day"])
    assert dates.size == size//5
    if dev:
        dates = dates[20:]
        ends = ("2021-09-11", "2021-09-30") if stage == "early" else ("2021-10-21", "2021-11-09")
        assert tuple(dates[[0, -1]]) == ends
    keep = np.isin(baseline["day"], dates)
    base = daily(baseline, dates)
    records, days, focus = [], [], []
    for method in ("cumulative", *METHODS):
        folder = "e283_water_feedback" if method == "cumulative" else "e284_prospective"
        a = load_file(results/folder/part/f"{method}.npz", size)
        for key in ("day", "member"):
            np.testing.assert_array_equal(a[key], baseline[key])
        extra = {}
        if method == "cumulative":
            check_decisions(a, method)
        else:
            extra = audit(a, method, keep)
        diff = daily(a, dates) - base
        change = diff.mean()
        saving = -100*change.air/base.air.mean()
        basic, strong = passed(saving, change.nh, change["do"], change.mean_nh4, .5 if dev else 0.)
        label = dict(seed=seed, stage=stage, world=world, method=method)
        days.append(diff.assign(**label, base_air=base.air).reset_index())
        records.append(dict(**label, **change.to_dict(), saving_pct=saving, basic=basic, strong=strong,
                            allowed_pct=100*a["allowed"][keep].mean(), **extra))
        if (seed, stage, world) == (10, "check", "raw"):
            row, = np.flatnonzero((a["day"] == "2021-07-29") & (a["member"] == 3))
            t = 27
            focal = dict(**label, day=a["day"][row], member=3, next_sample=t+1,
                         baseline_nh4=baseline["nh4"][row,t], nh4=a["nh4"][row,t],
                         estimated_reference_nh4=a["estimated_nh4"][row,t],
                         allowed=a["allowed"][row,t], air=a["air"][row,t],
                         remaining_holds=np.count_nonzero(~a["allowed"][row,t+1:]))
            if method in METHODS:
                focal.update(extra_hold=a["extra_hold"][row,t], cut_air=a["cut_air"][row,t],
                             hold_air=a["hold_air"][row,t])
                for action in ("cut", "hold"):
                    for label_name, value in zip(("nh", "do", "mean_nh4_sum"), a[action+"_excess"][row,t]):
                        focal[f"{action}_excess_{label_name}"] = value
            focus.append(focal)
    return records, days, focus


def report(results, seeds, stages, worlds):
    metrics, days, focus = [], [], []
    for seed in seeds:
        for stage in stages:
            for world in worlds:
                r, d, f = stage_report(results, seed, stage, world)
                metrics.extend(r)
                days.extend(d)
                focus.extend(f)
    frame = pd.DataFrame(metrics)
    assert not frame.duplicated(["seed", "stage", "world", "method"]).any()
    if len(stages) != 4 or len(worlds) != 2:
        print(frame.to_csv(index=False), end="")
        return
    out = results/"e284_prospective"
    if len(seeds) == 1:
        out = out/f"s{seeds[0]}"
    decision = verdict(frame)
    for name, table in (("metrics", frame), ("daily", pd.concat(days)), ("verdict", decision)):
        save_complete(table, out/f"{name}.csv")
    if focus:
        assert len(focus) == 3
        save_complete(pd.DataFrame(focus), out/"july29.csv")
    print(decision.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    p.add_argument("--stage", choices=STAGES)
    p.add_argument("--world", choices=WORLDS)
    a = p.parse_args()
    report(a.results, [a.seed] if a.seed else range(10, 15),
           [a.stage] if a.stage else STAGES, [a.world] if a.world else WORLDS)
