"""Check that matched schedules differ only by timing and reproduce identical physical paths when equal."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from allocation import PROJECT, STAGES, WORLDS


def compare(root, seed, stage, world):
    directory = root / PROJECT / f"s{seed}" / stage / world
    rows = []
    with np.load(directory / "opportunity.npz") as primary:
        dates = np.unique(primary["day"])
        selected = np.isin(primary["day"], dates[-20:]) if stage in ("early", "late") else np.ones(len(primary["day"]), bool)
        for other in ("greedy", "clock"):
            with np.load(directory / f"{other}.npz") as control:
                for key in ("day", "member", "quota"):
                    np.testing.assert_array_equal(primary[key], control[key])
                a, b = primary["profile"][selected], control["profile"][selected]
                np.testing.assert_array_equal(np.sort(a, axis=1), np.sort(b, axis=1))
                same = (a == b).all(axis=1)
                for key in ("air", "nh4", "max_do", "decision_obs"):
                    np.testing.assert_array_equal(primary[key][selected][same], control[key][selected][same])
                delta = (primary["air"][selected] - control["air"][selected]).sum(axis=1) * .25
                rows.append(dict(seed=seed, stage=stage, world=world, control=other, episodes=len(a),
                                 equal_order=same.sum(), changed_slots=(a != b).sum(), slots=a.size,
                                 extra_air_m3_per_day=delta.mean()))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, choices=range(10, 15), default=range(10, 15))
    args = p.parse_args()
    records = [row for s in args.seeds for stage in STAGES for w in WORLDS
               for row in compare(args.root, s, stage, w)]
    print(pd.DataFrame(records).to_csv(index=False), end="")
