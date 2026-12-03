"""Reintegrate physical results and enumerate the matched stop allocations by date."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from stop import HERE, PROJECT, pi, reached, rp


def measure(path, end):
    air, nh, do = path[:, :end].transpose(2, 0, 1)
    return np.column_stack((.25*air.sum(1), 15*(nh>4).sum(1), 15*(do>2).sum(1), nh.mean(1)))


def verify(root, seed):
    folder = f"s{seed}"
    study = pi.HistoricalStudy(seed, root/rp.first.PROJECT)
    dest = root/PROJECT/folder
    decisions = pd.read_csv(root/reached.prices.PROJECT/folder/"decisions.csv").query("method=='guarded'")
    target = pd.read_csv(dest/"metrics.csv").set_index(["stage","world","method","end"])
    counts = []
    for stage in ("fit","check"):
        for world in rp.WORLDS:
            case, menu, _ = rp.available.add_direction(root, study, seed, stage, world)
            days, members = case[:2]
            log = decisions.query("stage==@stage and world==@world").set_index(["day","member"])
            keys = list(zip(days, members))
            supported = np.array([k in log.index for k in keys])
            routes = menu[log.replan.reindex(keys, fill_value=0).to_numpy(int), np.arange(len(days))]
            continued = case[5][routes, np.arange(len(days))]
            with np.load(dest/f"{stage}_{world}.npz") as f:
                stopped, gate = f["stop"], f["gate"]
                np.testing.assert_array_equal(f["day"], days)
                np.testing.assert_array_equal(f["member"], members)
            assert not (gate & ~supported).any()
            counts.append(dict(seed=seed, stage=stage, world=world, eligible=int(supported.sum()),
                               stopped=int(gate.sum()), changed=int((gate & (continued!=stopped).any(axis=(1,2))).sum())))
            for end in (95, 120):
                keep, off, release = [measure(x, end) for x in (continued, case[6], stopped)]
                released = np.where(gate[:, None], release, keep)
                expected = keep.copy()
                for day in np.unique(days):
                    rows = np.flatnonzero((days==day) & supported)
                    if not len(rows):
                        continue
                    totals = []
                    for ids in combinations(range(len(rows)), int(gate[rows].sum())):
                        subset = keep[rows].copy()
                        subset[list(ids)] = release[rows[list(ids)]]
                        totals.append(subset)
                    expected[rows] = np.mean(totals, axis=0)
                for method, value in (("continue",keep), ("stop",release), ("sensor",released), ("matched",expected)):
                    diff = (value-off).mean(0)
                    saving = -100*diff[0]/off[:,0].mean()
                    stored = target.loc[stage,world,method,end]
                    np.testing.assert_allclose(np.r_[saving,diff], stored[["saving","air","nh","do","mean_nh"]].to_numpy(float),
                                               rtol=0, atol=1e-8)
                    assert stored.half == (saving>=.5-1e-9 and (diff[1:]<=np.array([0.,0.,.05])+1e-9).all())
    print(seed, "physical integration and matched subsets verified", flush=True)
    return counts


if __name__ == "__main__":
    root = Path(sys.argv[1])
    seeds = list(map(int, sys.argv[2:])) or list(range(10,15))
    counts = [row for s in seeds for row in verify(root, s)]
    if len(sys.argv) == 2:
        pd.DataFrame(counts).to_csv(HERE/"activity.csv", index=False)
