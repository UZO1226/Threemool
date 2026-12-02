"""Count distinct four-day analog sets and executed schedule changes at the same decision time."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def compare(project, stages):
    entries = []
    for seed in range(10, 15):
        for stage in stages:
            cell = project / f"s{seed}" / stage / "raw"
            with np.load(cell / "ordered_prefix.npz") as main:
                dates = main["day"][::5]
                codes = main["code"][::5]
                neighbors = np.sort(main["neighbors"], axis=1)
            for method in ("last_reading", "mean_reading", "opening_only"):
                with np.load(cell / (method + ".npz")) as control:
                    np.testing.assert_array_equal(dates, control["day"][::5])
                    diff = codes != control["code"][::5]
                    changed = (neighbors != np.sort(control["neighbors"], axis=1)).any(axis=1)
                    assert np.all(~diff | changed)
                    entries.append(dict(seed=seed, stage=stage, method=method, days=len(dates),
                                        changed_neighbors=int(changed.sum()), changed_schedules=int(diff.sum())))
    return pd.DataFrame(entries)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    args = p.parse_args()
    print(compare(args.project, ("fit", "check")).to_csv(index=False), end="")
