"""Audit policy selections, physical trajectories and the four registered admission criteria."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
import pandas as pd

from profiles import METHODS, PROFILES, STAGES, WORLDS
from summary import daily, load_file, passed, save_complete, verdict


PROFILE_PROJECT = "e286_paired_profiles"
DEFAULT_SOURCES = {method: PROFILE_PROJECT for method in METHODS}


def stage_results(root, seed, stage, world, sources=DEFAULT_SOURCES, *, profiles=PROFILES):
    rel = Path(f"s{seed}")/stage/world
    dev = stage in ("early","late")
    n = 200 if dev else 60
    base = load_file(root/"e281_flow_memory"/rel/"baseline.npz", n)
    dates = np.unique(base["day"])
    assert len(dates) == n//5
    if dev:
        start = "2021-09-11" if stage == "early" else "2021-10-21"
        scoring = pd.date_range(start, periods=20).strftime("%Y-%m-%d").to_numpy()
        np.testing.assert_array_equal(dates[20:], scoring)
        dates = scoring
    keep = np.isin(base["day"],dates)
    original = daily(base,dates)
    rows, days = [], []
    for method, source in sources.items():
        a = load_file(root/source/rel/f"{method}.npz", n)
        for k in ("day","member"):
            np.testing.assert_array_equal(a[k],base[k])
        ids = a["profile"]
        assert ids.shape == (n,7) and ids.dtype.kind in "iu" and ((ids >= 0) & (ids < 4)).all()
        first = np.repeat(profiles[ids], 6, axis=2).reshape(n,84)
        np.testing.assert_array_equal(a["scale"],np.column_stack([first,np.full((n,11),1000)]))
        neutral = (ids == 0).all(axis=1)
        for k in ("air","nh4","max_do"):
            np.testing.assert_array_equal(a[k][neutral],base[k][neutral])
        delta = daily(a, dates) - original
        change = delta.mean()
        saving = -100*change.air/original.air.mean()
        basic,strong = passed(saving,change.nh,change["do"],change.mean_nh4,.5 if dev else 0.)
        label = dict(seed=seed,stage=stage,world=world,method=method)
        counts = np.bincount(ids[keep].ravel(),minlength=4)
        assert counts.sum() == 7 * keep.sum()
        rows.append(dict(**label,**change.to_dict(),saving_pct=saving,basic=basic,strong=strong,
                         **dict(zip(("neutral","flat","front","back"),counts))))
        days.append(delta.assign(**label, base_air=original.air).reset_index())
    return rows, days


def report(root,seeds,stages,worlds,project=PROFILE_PROJECT,sources=DEFAULT_SOURCES):
    rows, days = [], []
    for seed in seeds:
        for stage in stages:
            for world in worlds:
                metrics,frames = stage_results(root,seed,stage,world,sources)
                rows.extend(metrics)
                days.extend(frames)
    m = pd.DataFrame(rows)
    assert not m.duplicated(["seed","stage","world","method"]).any()
    if len(stages)<4 or len(worlds)<2:
        print(m.to_csv(index=False), end="")
        return
    out = root/project
    if len(seeds)==1:
        out = out/f"s{seeds[0]}"
    result = verdict(m)
    with (out / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name,table in (("metrics",m),("daily",pd.concat(days)),("verdict",result)):
            save_complete(table,out/f"{name}.csv")
    print(result.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--stage",choices=STAGES)
    p.add_argument("--world",choices=WORLDS)
    a=p.parse_args()
    report(a.root,[a.seed] if a.seed is not None else range(10,15),
           [a.stage] if a.stage else STAGES,[a.world] if a.world else WORLDS)
