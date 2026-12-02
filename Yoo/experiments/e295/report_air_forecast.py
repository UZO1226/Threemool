"""Summarize signed and absolute forecast errors against every selected directly simulated intervention."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
import pandas as pd

from inflow_update import PROJECT, STAGES
from profile_results import save_complete


def report(root, stage):
    folder = root / PROJECT
    target = pd.read_csv(folder / f"air_timing_{stage}.csv")
    target = target[(target.method == "current_start") & (target.code != 0)]
    frames = [pd.read_csv(folder / f"s{s}" / f"direct_air_replay_{stage}.csv") for s in target.seed.unique()]
    if not frames:
        return pd.DataFrame(columns=["world", "interval", "active", "mean_bias_m3", "mean_absolute_error_m3"])
    key = ["seed","world","day","code"]
    frame = pd.concat(frames).set_index(key).sort_index()
    target = target.set_index(key).sort_index()
    pd.testing.assert_index_equal(frame.index, target.index)
    assert frame.index.is_unique and (frame.stage == stage).all()
    np.testing.assert_allclose(frame[["measured_during","measured_after"]].to_numpy(),
                               target[["during_m3","after_m3"]].to_numpy(), rtol=0, atol=1e-9)
    rows = []
    for world, group in frame.groupby("world"):
        for phase in ("during", "after", "total"):
            if phase == "total":
                predicted = group.predicted_during + group.predicted_after
                measured = group.measured_during + group.measured_after
            else:
                predicted = group["predicted_"+phase]
                measured = group["measured_"+phase]
            error = predicted - measured
            rows.append(dict(world=world, interval=phase, active=len(error), mean_bias_m3=error.mean(),
                             mean_absolute_error_m3=error.abs().mean()))
    result = pd.DataFrame(rows)
    for _, group in result.groupby("world"):
        intervals = group.set_index("interval")
        parts = intervals.loc[["during","after"]]
        np.testing.assert_allclose(parts.mean_bias_m3.sum(), intervals.at["total","mean_bias_m3"],
                                   rtol=0, atol=1e-9)
        assert intervals.at["total","mean_absolute_error_m3"] <= parts.mean_absolute_error_m3.sum() + 1e-9
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--stage", choices=STAGES, required=True)
    args = p.parse_args()
    result = report(args.root, args.stage)
    folder = args.root / PROJECT
    with (folder / ".air_error.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        save_complete(result, folder / f"direct_air_error_{args.stage}.csv")
    print(result.to_string(index=False))
