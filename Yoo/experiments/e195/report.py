"""Aggregate sensitivities within seeds and paired mean effects within dates."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def summarize(root, out):
    frames = []
    for p in (108, 148):
        for s in range(10, 15):
            frame = pd.read_csv(root / f"p{p}_s{s}/events.csv.gz", float_precision="round_trip")
            assert not frame.duplicated(["arm","episode"]).any()
            frames.append(frame.assign(prefix=p, seed=s))
    all_events = pd.concat(frames, ignore_index=True)
    rows = []
    for (p,s), block in all_events.groupby(["prefix","seed"]):
        target_sd = block.loc[block.arm == "original", "air"].std()
        assert target_sd > 0
        for arm, g in block.groupby("arm"):
            changed = g.first_choice_lag > 0
            rows.append(dict(prefix=p,seed=s,arm=arm,n=len(g),air_sd=g.air.std(),ratio=g.air.std()/target_sd,
                             air_mean=g.air.mean(),nh_mean=g.nh.mean(),do_mean=g["do"].mean(),
                             changed=changed.sum(),median_lag=g.loc[changed,"first_choice_lag"].median(),
                             above_100=(g.air.abs()>100).sum(),initial_min=g.initial.min(),initial_max=g.initial.max()))
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "sensitivity.csv", index=False)
    intervals = []
    for p,g in all_events.groupby("prefix"):
        indexed = g.pivot(index=["day","seed","member"], columns="arm", values="air")
        assert indexed.notna().all().all()
        dates = (indexed.original - indexed.unit).groupby("day").mean().to_numpy()
        rng = np.random.default_rng(195)
        means = rng.choice(dates, (2000,len(dates)), replace=True).mean(axis=1)
        lo, hi = np.quantile(means,[.025,.975])
        intervals.append(dict(prefix=p,dates=len(dates),dates_mean=dates.mean(),lo=lo,hi=hi))
    pd.DataFrame(intervals).to_csv(out / "mean_differences.csv", index=False)
    print(summary.groupby(["prefix","arm"])[["ratio","air_mean","nh_mean","do_mean"]].mean().round(3))
    print(summary.groupby(["prefix","arm"])[["changed","above_100"]].sum())
    print(intervals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    summarize(args.root, args.out)
