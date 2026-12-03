"""Independently integrate endpoints, check the sensor timeline and reproduce prior controls."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e500"))
from verify import verify

PROJECT = "e513_two_stage_delivery"
METHODS = ("frozen", "flow", "water", "anticipate")


def audit(root):
    verify(root, HERE, PROJECT, METHODS, tuple(("frozen", m) for m in METHODS[1:]))
    decisions = pd.read_csv(HERE/"decisions.csv")
    stats = []
    for (seed, stage, world), group in decisions.groupby(["seed", "stage", "world"]):
        name = f"{stage}_{world}"
        folder = f"s{seed}"
        with np.load(root/"e416_four_flow_choices"/folder/f"{name}.npz") as f:
            days, members, code, paths = [f[k] for k in ("day", "member", "code", "paths")]
        rows = np.flatnonzero(code)
        with np.load(root/"e500_replan_after_first_delivery"/folder/f"{name}_observed.npz") as f:
            parent = f["mask"][rows]
        with np.load(root/PROJECT/folder/f"{name}_frozen.npz") as f:
            frozen = f["mask"][rows]
        with np.load(root/"e511_calibrated_two_edits"/folder/f"{name}_plain.npz") as f:
            np.testing.assert_array_equal(frozen, f["mask"][rows])
        for method in METHODS:
            cell = group[group.method == method].set_index(["day", "member"]).loc[list(zip(days[rows], members[rows]))]
            at45, chosen = cell.at45.to_numpy(int), cell.chosen.to_numpy(int)
            t = 15+6*((code[rows]-1)//3)
            np.testing.assert_array_equal(cell.step60, t+1)
            np.testing.assert_array_equal(at45 % 4, chosen % 4)
            np.testing.assert_array_equal(cell.parent, parent)
            np.testing.assert_array_equal(cell.frozen, frozen)
            if method != "anticipate":
                np.testing.assert_array_equal(at45, frozen)
            if method == "frozen":
                np.testing.assert_array_equal(chosen, frozen)
            for masks in (at45, chosen):
                assert all(int(m ^ p).bit_count() <= 2 and int(m).bit_count() <= 3 for m, p in zip(masks, parent))
            np.testing.assert_allclose(cell.second_flow, paths[chosen, rows, t, 0], atol=1e-9, rtol=0)
            current = paths[chosen, rows, t, 1:].astype(np.float32).astype(float)
            previous = paths[chosen, rows, t-1, 1:].astype(np.float32).astype(float)
            np.testing.assert_allclose(cell[["nh_change","do_change"]], current-previous, atol=1e-10, rtol=0)
            for r, a, c, end in zip(rows, at45, chosen, t+1):
                np.testing.assert_array_equal(paths[a, r, :end], paths[c, r, :end])
            stats.append(dict(seed=seed, stage=stage, world=world, method=method, active=len(rows),
                              changed_first=int(((frozen % 4) != (at45 % 4)).sum()),
                              changed_later=int((at45 != chosen).sum()),
                              changed_later_path=int((paths[at45, rows] != paths[chosen, rows]).any(axis=(1,2)).sum())))
    pd.DataFrame(stats).to_csv(HERE/"timing.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    audit(p.parse_args().root)
