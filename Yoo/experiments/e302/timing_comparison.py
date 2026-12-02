"""Pair load and fixed-schedule paths on each date and decompose physical changes."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

COLUMNS = ("air", "nh", "do", "mean_nh4")


def daily(path, *, baseline=False):
    with np.load(path) as r:
        dates = np.unique(r["day"])
        n = len(dates)
        np.testing.assert_array_equal(r["day"], np.repeat(dates, 5))
        np.testing.assert_array_equal(r["member"], np.tile(np.arange(5), n))
        codes = np.zeros(n, dtype=int) if baseline else r["code"][::5]
        if not baseline:
            np.testing.assert_array_equal(r["code"], np.repeat(codes, 5))
        air, nh, oxygen = [r[k].reshape(n, 5, 95) for k in ("air","nh4","max_do")]
        return dates, codes, np.column_stack((.25 * air.sum(axis=2).mean(axis=1),
            15 * (nh > 4).sum(axis=2).mean(axis=1), 15 * (oxygen > 2).sum(axis=2).mean(axis=1),
            nh.mean(axis=(1, 2))))


def describe(a, b):
    if a == b:
        return "unchanged"
    if b == 0:
        return "added"
    if a == 0:
        return "cancelled"
    if (a-1)//3 == (b-1)//3:
        return "same_slot_new_profile"
    if (a-1)%3 == (b-1)%3:
        return "new_slot_same_profile"
    return "new_slot_new_profile"


def compare(project, stages):
    rows = []
    for seed in range(10,15):
        for stage in stages:
            metrics = pd.read_csv(project/f"s{seed}"/f"metrics_{stage}.csv")
            for world in ("raw","refit"):
                folder = project/f"s{seed}"/stage/world
                dates, load, a = daily(folder/"load.npz")
                fixed_dates, fixed, b = daily(folder/"fixed.npz")
                np.testing.assert_array_equal(dates,fixed_dates)
                ix = slice(-20,None) if stage in ("early","late") else slice(None)
                delta = a[ix] - b[ix]
                expected = metrics[metrics.world==world].set_index("method")[list(COLUMNS)]
                np.testing.assert_allclose(delta.mean(axis=0), expected.loc["load"]-expected.loc["fixed"],
                                           rtol=0, atol=1e-8)
                for day,l,f,change in zip(dates[ix],load[ix],fixed[ix],delta,strict=True):
                    kind = describe(l,f)
                    if kind == "unchanged":
                        np.testing.assert_array_equal(change,0.)
                    rows.append(dict(seed=seed,stage=stage,world=world,day=day,load_code=l,fixed_code=f,
                                     decision=kind,**dict(zip(COLUMNS,change,strict=True))))
    table = pd.DataFrame(rows)
    for key in ("load_code","fixed_code"):
        grid = table.pivot(index=["seed","stage","day"],columns="world",values=key)
        np.testing.assert_array_equal(grid.raw,grid.refit)
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("stages",nargs="+",choices=("fit","check","early","late"))
    args=p.parse_args()
    print(compare(args.project,args.stages).to_csv(index=False),end="")
