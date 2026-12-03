"""Reintegrate all executed masks and verify first-flow changes on matched states."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e541.dose import program
from e581.verify import integrate


def run(root):
    log = pd.read_csv(HERE/"decisions.csv")
    keys = ["seed", "stage", "world", "method", "source", "end"]
    metrics = pd.read_csv(HERE/"metrics.csv").set_index(keys)
    old = pd.read_csv(HERE.parent/"e583"/"metrics.csv").assign(source="forecast").set_index(keys)
    pd.testing.assert_frame_equal(metrics.loc[old.index, old.columns], old, atol=1e-8, rtol=0)
    for (seed, stage, world), frame in log.groupby(keys[:3]):
        folder = f"s{seed}"
        day, member, code, _, state, original, _ = program(root, folder, stage, world)
        rows = np.flatnonzero(state["neighbors"])
        index = list(zip(day[rows], member[rows]))
        with np.load(root/"e416_four_flow_choices"/folder/f"{stage}_{world}.npz") as f:
            paths = f["paths"]
        with np.load(root/"e325_overnight"/folder/stage/world/"neutral.npz") as f:
            off = np.stack([f[k] for k in ("air", "nh4", "max_do")], axis=-1)
        for method, baseline in frame[frame.source=="forecast"].groupby("method"):
            for source, g in frame[frame.method==method].groupby("source"):
                masks = original.copy()
                for slot in (1, 2, 3):
                    old_slot = baseline[baseline.slot==slot].set_index(["day","member"]).loc[index]
                    new = g[g.slot==slot].set_index(["day","member"]).loc[index]
                    prior = state["at45"][rows]%2 if slot==1 else masks[rows]%(1 << slot)
                    np.testing.assert_array_equal(new.prefix, prior)
                    np.testing.assert_array_equal(new.plan%(1 << slot), prior)
                    np.testing.assert_array_equal(new.matched_plan%(1 << slot), old_slot.prefix)
                    time = 15+6*((code[rows]-1)//3)+slot-1
                    changed = paths[new.matched_plan, rows, time, 0] != paths[old_slot.plan, rows, time, 0]
                    np.testing.assert_array_equal(new.matched_changed, changed)
                    masks[rows] = new.plan
                for end in (95, 120):
                    neutral = integrate(off, end)
                    diff = integrate(paths[masks, np.arange(len(day))], end)-neutral
                    saving = -100*diff[0]/neutral[0]
                    row = metrics.loc[seed, stage, world, method, source, end]
                    np.testing.assert_allclose(np.r_[diff, saving], row[["air","nh","do","mean_nh","saving"]].to_numpy(float), atol=1e-8, rtol=0)
                    water = (diff[1:] <= np.array([0.,0.,.05])+1e-9).all()
                    assert water==row.water and (water and saving>=.5-1e-9)==row.half
    assert len(metrics)==480
    print("Verified", len(log), "first-flow contrasts and 480 endpoints")


if __name__=="__main__":
    run(Path(sys.argv[1]))
