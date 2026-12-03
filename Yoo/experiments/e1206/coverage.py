"""Can a single airflow scale picked on earlier dates replace a reference policy?"""
import hashlib
from itertools import product
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1198"))
from daily_air import ROOT, dates

ARMS = ("full", "frozen")
MODES = ("off", "on")
WORLDS = ("v11", "past148")
SCALES = (800, 900, 1000, 1100, 1200)
OUT = Path(os.environ.get("E1206_OUT", ROOT / "e1206"))
TABLES = Path(os.environ.get("E1206_TABLES", HERE))


def source(arm, seed, world, mode, scale):
    if scale == 1000:
        return ROOT / f"e174/main/{arm}/seed_{seed}/{world}_{mode}.npz"
    return ROOT / f"e187/main/{arm}/seed_{seed}/{world}_{mode}_{scale}.npz"


def read_daily():
    all_days, keep = dates(148)
    days = all_days[keep]
    daily = np.empty((2, 2, 8, 5, 2, len(days), 3))
    hashes = []
    for a, m, seed, s, w in product(range(2), range(2), range(8), range(5), range(2)):
        path = source(ARMS[a], seed, WORLDS[w], MODES[m], SCALES[s])
        hashes.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path}")
        with np.load(path) as log:
            rows = np.isin(log["day"], days)
            np.testing.assert_array_equal(log["day"][rows], np.repeat(days, 5))
            np.testing.assert_array_equal(log["member"][rows], np.tile(np.arange(5), len(days)))
            air, nh4, do = [log[key][rows] for key in ("air", "nh4", "do")]
            assert air.shape == nh4.shape == do.shape == (len(days)*5, 95)
            assert all(np.isfinite(x).all() for x in (air, nh4, do))
            np.testing.assert_equal(log["v_nh4"][rows], nh4 > 4)
            np.testing.assert_equal(log["v_do"][rows], do > 2)
            measurements = np.column_stack([air.sum(1, dtype=float)*.25,
                                            (nh4 > 4).sum(1)*15, (do > 2).sum(1)*15])
            daily[a, m, seed, s, w] = measurements.reshape(len(days), 5, 3).mean(1)
    (OUT / "inputs.sha256").write_text("\n".join(hashes)+"\n")
    np.savez_compressed(OUT / "daily.npz", days=days, daily=daily)
    return daily


def qualifies(candidate, ref):
    return (candidate[:, 0] <= .99*ref[:, 0]).all() and (candidate[:, 1:] <= ref[:, 1:]).all()


def compare(daily):
    early = daily[..., :16, :].mean(axis=-2)
    late = daily[..., 16:, :].mean(axis=-2)
    choices = []
    for a, m, seed in product(range(2), range(2), range(8)):
        refs = early[1-a, m, seed]
        pool = early[a, m, seed]
        for s, ref in enumerate(refs):
            if any((x <= ref).all() and (x < ref).any() for x in refs):
                continue
            valid = [i for i, x in enumerate(pool) if qualifies(x, ref)]
            chosen = max(valid, key=lambda i: (1-pool[i, :, 0]/ref[:, 0]).min()) if valid else None
            row = dict(arm=ARMS[a], shield=MODES[m], seed=seed, reference=SCALES[s],
                       chosen=SCALES[chosen] if valid else None, success=False)
            if valid:
                target = late[1-a, m, seed, s]
                cand = late[a, m, seed, chosen]
                row["success"] = qualifies(cand, target)
                for w, world in enumerate(WORLDS):
                    row[world+"_air_saved_pct"] = 100*(1-cand[w, 0]/target[w, 0])
                    row[world+"_nh4_delta_min"] = cand[w, 1]-target[w, 1]
                    row[world+"_do_delta_min"] = cand[w, 2]-target[w, 2]
            choices.append(row)
    pairs = pd.DataFrame(choices)
    pairs["chosen"] = pairs.chosen.astype("Int64")
    stats = pairs.groupby(["shield", "seed", "arm"]).agg(
        references=("reference", "size"), selected=("chosen", "count"), passed=("success", "sum"))
    stats["coverage"] = stats.passed/stats.references
    fractions = stats.coverage.unstack()
    wins = (fractions.full > fractions.frozen).groupby("shield").sum()
    print(stats.groupby(["shield", "arm"])[["references", "selected", "passed"]].sum())
    print("seed wins learned / ties / frozen")
    print(pd.concat([wins, (fractions.full == fractions.frozen).groupby("shield").sum(),
                     (fractions.full < fractions.frozen).groupby("shield").sum()], axis=1))
    print("Registered gate", bool((wins >= 7).all()))
    pairs.to_csv(TABLES/"choices.csv", index=False)
    stats.to_csv(TABLES/"coverage.csv")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    TABLES.mkdir(exist_ok=True, parents=True)
    compare(read_daily())
