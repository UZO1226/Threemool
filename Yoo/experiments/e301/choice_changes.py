"""Pair locked schedules with their actually operated codes before counting changes."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def compare(project, stages):
    rows = []
    for seed in range(10, 15):
        for stage in stages:
            cell = project / f"s{seed}"
            with np.load(cell / f"plans_{stage}.npz") as plan:
                original = plan["any_week"]
                for control in ("nominal", "recent_week", "any_week_sensor"):
                    other = plan[control]
                    for world in ("raw", "refit"):
                        for method, code in (("any_week", original), (control, other)):
                            with np.load(cell / stage / world / (method + ".npz")) as run:
                                np.testing.assert_array_equal(run["code"], np.repeat(code, 5))
                    rows.append(dict(seed=seed, stage=stage, control=control, days=len(original),
                                     changed=(original != other).sum(), abstained=((original == 0) & (other > 0)).sum(),
                                     added=((original > 0) & (other == 0)).sum(),
                                     exchanged=((original != other) & (original > 0) & (other > 0)).sum()))
    frame = pd.DataFrame(rows)
    np.testing.assert_array_equal(frame.changed, frame.abstained + frame.added + frame.exchanged)
    return frame


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    args = p.parse_args()
    print(compare(args.project, ("fit", "check")).to_csv(index=False), end="")
