"""Probe fixed-state GBM predictions in and below the recorded airflow range."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e30"))
from darrow_env import Dynamics, load_days


def run(root):
    prep = root / "e139/main/prefix108/prepared"
    split, days = load_days(prep / "data.pkl")
    idx = np.arange(20)*4
    def sample(name, offset=0):
        return np.repeat(np.concatenate([days[d][name][np.maximum(idx+offset, 0)]
                                         for d in split["train"]]), 5, axis=0)
    state, exo, frac, previous = sample("state"), sample("exo"), sample("frac"), sample("zone", -1)
    member = np.tile(range(5), 2160)
    rows = []
    for world, path in (("raw", prep), ("refit", root/"e198/prefix108")):
        dyn = Dynamics(path/"surrogate.pkl")
        for mode in ("recorded", "uniform_zones", "same_previous"):
            zero = {}
            for flow in (0, 250, 500, 1000, 1416, 2000, 3500, 8000):
                x = state.copy()
                zone = np.full_like(frac, flow/5) if mode == "uniform_zones" else flow*frac
                last = zone if mode == "same_previous" else previous
                for h in range(1, 5):
                    x = dyn.step(x, exo, zone, last, member)
                    last = zone
                    if h not in (1, 4):
                        continue
                    y = np.column_stack([x[:, 0], x[:, 2:].max(1)])
                    if flow == 0:
                        zero[h] = y.copy()
                    diff = y - zero[h]
                    rows.append(dict(model=world, mode=mode, minutes=h*15, flow=flow,
                                     nh=y[:,0].mean(), do=y[:,1].mean(),
                                     nh_diff_absmax=np.abs(diff[:,0]).max(),
                                     do_diff_absmax=np.abs(diff[:,1]).max(),
                                     fraction_changed=(np.abs(diff).max(1)>1e-8).mean()))
            print(world, mode, flush=True)
    out = root/"e217"
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out/"response.csv",index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
