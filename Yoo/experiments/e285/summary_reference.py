"""Verify the substituted signals and compare each closed-loop path with the same no-cut policy."""
import argparse
import fcntl
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from reference_input import METHODS, OBSERVER_SHA, STAGES, WORLDS
from summary import check_decisions, daily, load_file, passed, save_complete, verdict


def cell(results, seed, stage, world):
    rel = Path(f"s{seed}") / stage / world
    dev = stage in ("early", "late")
    n = 200 if dev else 60
    path = results / "e281_flow_memory" / rel / "baseline.npz"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    base = load_file(path, n)
    tracked = load_file(results / "e283_water_feedback" / rel / "cumulative.npz", n)
    dates = np.unique(base["day"])
    assert len(dates) == n // 5
    if dev:
        start = "2021-09-11" if stage == "early" else "2021-10-21"
        scoring = pd.date_range(start, periods=20).strftime("%Y-%m-%d").to_numpy()
        np.testing.assert_array_equal(dates[20:], scoring)
        dates = scoring
    keep = np.isin(base["day"], dates)
    baseline = daily(base, dates)
    rows, frames = [], []
    for method in ("estimated", *METHODS):
        trace = tracked if method == "estimated" else load_file(results / "e285_reference_input" / rel / f"{method}.npz", n)
        for k in ("day", "member"):
            np.testing.assert_array_equal(trace[k], base[k])
        assert trace["observer_sha"].item() == OBSERVER_SHA
        if method == "estimated":
            check_decisions(trace, "cumulative")
        else:
            assert trace["baseline_sha"].item() == digest
            np.testing.assert_array_equal(trace["used_nh4"], base["nh4"].astype(np.float32))
            expected_do = base["max_do"].astype(np.float32) if method == "both" else trace["estimated_do"]
            np.testing.assert_array_equal(trace["used_do"], expected_do)
            check_decisions(dict(trace, estimated_nh4=trace["used_nh4"], estimated_do=trace["used_do"]), "cumulative")
        label = dict(seed=seed, stage=stage, world=world, method=method)
        diff = daily(trace, dates) - baseline
        delta = diff.mean()
        saving = -100 * delta.air / baseline.air.mean()
        basic, strong = passed(saving, delta.nh, delta["do"], delta.mean_nh4, .5 if dev else 0.)
        frames.append(diff.assign(**label, base_air=baseline.air).reset_index())
        rows.append(dict(**label, **delta.to_dict(), saving_pct=saving, basic=basic, strong=strong,
                         allowed_pct=100 * trace["allowed"][keep].mean(),
                         changed_decisions=np.count_nonzero(trace["allowed"][keep] != tracked["allowed"][keep]),
                         transitions=trace["allowed"][keep].size))
    return rows, frames


def report(results, seeds, stages, worlds):
    rows, days = [], []
    for seed in seeds:
        for stage in stages:
            for world in worlds:
                metrics, daily_frames = cell(results, seed, stage, world)
                rows.extend(metrics)
                days.extend(daily_frames)
    frame = pd.DataFrame(rows)
    assert not frame.duplicated(["seed", "stage", "world", "method"]).any()
    if len(stages) < 4 or len(worlds) < 2:
        print(frame.to_csv(index=False), end="")
        return
    out = results / "e285_reference_input"
    if len(seeds) == 1:
        out = out / f"s{seeds[0]}"
    decision = verdict(frame)
    with (out / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name, table in (("metrics", frame), ("daily", pd.concat(days)), ("verdict", decision)):
            save_complete(table, out / f"{name}.csv")
    print(decision.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    p.add_argument("--stage", choices=STAGES)
    p.add_argument("--world", choices=WORLDS)
    a = p.parse_args()
    report(a.results, [a.seed] if a.seed is not None else range(10, 15),
           [a.stage] if a.stage else STAGES, [a.world] if a.world else WORLDS)
