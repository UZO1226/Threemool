"""Replay saved final and matched-state actions and integrate their full paths."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e541.dose import program


def integrate(trace, end):
    air, nh, oxygen = np.moveaxis(trace[:, :end], -1, 0)
    rows = len(air)
    return np.array([.25*air.sum()/rows, 15*(nh > 4).sum()/rows, 15*(oxygen > 2).sum()/rows, nh.mean()])


def verify(root):
    keys = ["seed", "stage", "world", "mode", "end"]
    metrics = pd.read_csv(HERE/"metrics.csv").set_index(keys)
    short = pd.read_csv(HERE.parent/"e580"/"exact_metrics.csv").query("method=='bundle'").assign(mode="short").set_index(keys)
    assert len(metrics) == 160
    pd.testing.assert_frame_equal(metrics.loc[short.index, short.columns.drop("method")], short.drop(columns="method"), atol=1e-9)
    records = pd.read_csv(HERE/"decisions.csv", float_precision="round_trip")
    for (seed, stage, world), group in records.groupby(keys[:3]):
        folder = f"s{seed}"
        day, member, code, _, state, original, _ = program(root, folder, stage, world)
        with np.load(root/"e416_four_flow_choices"/folder/f"{stage}_{world}.npz") as f:
            paths = f["paths"]
        rows = np.flatnonzero(state["neighbors"])
        with np.load(root/"e325_overnight"/folder/stage/world/"neutral.npz") as f:
            neutral = np.stack([f[k] for k in ("air", "nh4", "max_do")], axis=-1)
        for mode, decisions in group.groupby("mode"):
            masks = original.copy()
            for j in (1, 2, 3):
                selected = decisions[decisions.slot == j].set_index(["day", "member"]).loc[list(zip(day[rows], member[rows]))]
                prefixes = state["at45"][rows]%2 if j == 1 else masks[rows]%(1 << j)
                np.testing.assert_array_equal(prefixes, selected.prefix)
                masks[rows] = selected["mask"]
                t = 15+6*((code[rows]-1)//3)+j-1
                np.testing.assert_array_equal(paths[selected.fixed_mask, rows, t, 0], selected.fixed_flow)
            for end in (95, 120):
                off = integrate(neutral, end)
                diff = integrate(paths[masks, np.arange(len(day))], end)-off
                saving = -100*diff[0]/off[0]
                entry = metrics.loc[seed, stage, world, mode, end]
                np.testing.assert_allclose(np.r_[diff, saving], entry[["air","nh","do","mean_nh","saving"]].to_numpy(float), atol=1e-8, rtol=0)
                safe = (diff[1:] <= np.array([0., 0., .05])+1e-9).all()
                assert safe == entry.water and (safe and saving >= .5-1e-9) == entry.half
    print("160 endpoints and all matched first flows reproduced")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
