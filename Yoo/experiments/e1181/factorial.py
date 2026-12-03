"""Compare four frozen controller curves at common airflow in each paired seed."""
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e135"))
from report import METRICS, SCALES, SEEDS, day_metrics

SOURCE = Path("/home/jio/fcsrl_src/results/e139/main")
OUT = Path(os.getenv("E1181_OUT", "/home/jio/fcsrl_src/results/e1181"))
TABLES = Path(os.getenv("E1181_TABLES", HERE))
ARMS = ["base", "actor", "base_risk", "combined"]
EFFECTS = ["C-A","R-B","C-R","A-B","interaction"]


def evaluate(curves):
    low = curves[:,:,0].min(1).max()
    high = curves[:,:,0].max(1).min()
    if low >= high:
        return low, high, np.full((4,3), np.nan)
    grid = np.linspace(low, high, 21)
    levels = []
    for points in curves:
        order = np.argsort(points[:,0])
        water = points[order, 1:4]
        air = points[order,0]
        if (np.diff(air) == 0).any():
            air, group = np.unique(air, return_inverse=True)
            water = np.stack([water[group == i].mean(0) for i in range(len(air))])
        levels.append([np.interp(grid, air, column).mean() for column in water.T])
    return low, high, np.array(levels)


def effects(level):
    b, a, r, c = level
    interaction = (c-a) - (r-b)
    np.testing.assert_allclose(interaction, (c-r) - (a-b), atol=1e-10)
    return np.stack([c-a, r-b, c-r, a-b, interaction])


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    TABLES.mkdir(parents=True,exist_ok=True)
    previous = pd.read_csv(HERE.parent/"e139/operating_points.csv").set_index(["prefix","arm","seed","scale"])
    rows, seed_rows, intervals = [], [], []
    for prefix in (108,148):
        directory = SOURCE / f"prefix{prefix}/evaluated"
        daily = np.array([[[day_metrics(directory/f"seed_{s}/{arm}_{scale}.npz") for scale in SCALES]
                            for arm in ARMS] for s in SEEDS])
        assert daily.shape == (5,4,5,40,5)
        points = daily.mean(3)
        for i,s in enumerate(SEEDS):
            for j,arm in enumerate(ARMS):
                for k,scale in enumerate(SCALES):
                    old = previous.loc[(prefix,arm,s,scale/1000),METRICS]
                    np.testing.assert_allclose(points[i,j,k],old,atol=1e-8,rtol=0)
        observed = []
        for s,curves in zip(SEEDS,points):
            lo, hi, levels = evaluate(curves)
            for arm,level in zip(ARMS,levels):
                rows.append([prefix,s,lo,hi,arm,*level])
            delta = effects(levels)
            observed.append(delta)
            for effect,v in zip(EFFECTS,delta):
                seed_rows.append([prefix,s,effect,*v])
        rng = np.random.default_rng(135)
        draws = np.full((2000,5,3), np.nan)
        for n in range(2000):
            seeds = rng.integers(5,size=5)
            days = (rng.integers(40,size=(8,1))+np.arange(5)) % 40
            w = np.bincount(days.ravel(), minlength=40)/40
            curves = np.einsum("sazdk,d->sazk",daily,w)
            values = [evaluate(curves[i])[2] for i in seeds]
            if np.isfinite(values).all():
                draws[n] = effects(np.mean(values,axis=0))
        valid = np.isfinite(draws[:,0,0])
        ok_seeds = np.isfinite(np.asarray(observed)[:,0,0])
        mean = np.mean(observed,axis=0)
        bounds = np.percentile(draws[valid], [2.5,97.5], axis=0) if valid.any() else np.full((2,5,3),np.nan)
        for j,effect in enumerate(EFFECTS):
            for k,metric in enumerate(METRICS[1:4]):
                intervals.append([prefix,effect,metric,mean[j,k],*bounds[:,j,k],ok_seeds.sum(),valid.sum()])
        np.savez_compressed(OUT/f"prefix{prefix}.npz",daily=daily,draws=draws,per_seed=observed)
    pd.DataFrame(rows,columns=["prefix","seed","low","high","arm",*METRICS[1:4]]).to_csv(TABLES/"levels.csv",index=False)
    pd.DataFrame(seed_rows,columns=["prefix","seed","effect",*METRICS[1:4]]).to_csv(TABLES/"by_seed.csv",index=False)
    table = pd.DataFrame(intervals,columns=["prefix","effect","metric","estimate","lo","hi","valid_seeds","valid_draws"])
    table.to_csv(TABLES/"contrasts.csv",index=False)
    print(table.query("effect=='interaction'").to_string(index=False))


if __name__ == "__main__":
    main()
