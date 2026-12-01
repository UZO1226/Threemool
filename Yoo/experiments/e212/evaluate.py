"""Compare matched-air mixtures of level or trend rules with the original shield."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("level_evaluation", HERE.parent / "e211/evaluate.py")
levels = module_from_spec(spec)
spec.loader.exec_module(levels)

METRICS = ["air", "nh", "do"]
TOL = 1e-7


def compare(points, target):
    # Air and total mass are equalities. The scalar variable allows negative gaps.
    air, nh, do = target
    n = len(points)
    eq = [[*np.ones(n), 0.], [*((points[:, 0] - air) / 1000), 0.]]
    constraints = [[*points[:, 1], -1.], [*points[:, 2], -1.]]
    result = linprog([*np.zeros(n), 1.], A_ub=constraints, b_ub=[nh, do],
                     A_eq=eq, b_eq=[1., 0.], bounds=[(0., None)] * n + [(None, None)])
    row = dict(air=air, nh=nh, do=do, eligible=result.success, near=False, strict=False, guard_leads=False)
    if not result.success:
        assert result.status == 2 and (air < min(points[:, 0]) or air > max(points[:, 0]))
        return row
    weights = result.x[:-1]
    matched = weights @ points
    np.testing.assert_allclose(matched[0], air, atol=1e-6, rtol=0)
    gap = max(matched[1] - nh, matched[2] - do)
    np.testing.assert_allclose(gap, result.fun, atol=TOL, rtol=0)
    mins = []
    for j in (1, 2):
        sol = linprog(points[:, j], A_eq=np.array(eq)[:, :n], b_eq=[1., 0.])
        assert sol.success
        mins.append(sol.fun)
    row.update(gap=gap, near=gap <= 3 + TOL, strict=gap <= TOL,
               guard_leads=nh < mins[0] - 3 - TOL and do <= mins[1] + 3 + TOL,
               min_nh=mins[0], min_do=mins[1], mix_nh=matched[1], mix_do=matched[2],
               weights=",".join(f"{w:.14g}" for w in weights))
    return row


def run(root):
    masks = pd.read_csv(HERE.parent / "e211/dates.csv")
    frames, rows = [], []
    for prefix, dates in masks.groupby("prefix"):
        days = dates.day.tolist()
        assert len(days) == 40 and sorted(days) == days
        for world, seed in product(("raw", "refit"), range(10, 15)):
            cell = Path(world) / f"p{prefix}_s{seed}"
            archive = {"actor": root/"e199"/cell/"actor_1000.npz",
                       "shield": root/"e201"/cell/"shield_actor_1000.npz"}
            for level in levels.RULES[1:]:
                trend = level.replace("rule", "trend")
                archive[level] = root/"e211"/cell/(level + ".npz")
                archive[trend] = root/"e212"/cell/(trend + ".npz")
            daily = {name: levels.day_scores(path, days) for name, path in archive.items()}
            for policy, data in daily.items():
                frames.append(data.reset_index().assign(policy=policy, prefix=prefix, model=world, seed=seed))
            for subset, keep in [("all", days), ("replay", dates.loc[dates.replay_free, "day"])]:
                means = {key: data.loc[keep, METRICS].mean().to_numpy() for key, data in daily.items()}
                for family in ("rule", "trend"):
                    names = [key.replace("rule", family) for key in levels.RULES]
                    result = compare(np.stack([means[k] for k in names]), means["shield"])
                    rows.append(dict(prefix=prefix, subset=subset, days=len(keep), model=world,
                                     seed=seed, family=family, **result))
    table = pd.DataFrame(rows)
    keys = ["prefix", "subset", "days"]
    counts = table.groupby([*keys, "family", "seed"])[["eligible", "near", "strict", "guard_leads"]].all()
    totals = counts.groupby([*keys, "family"]).sum().reset_index()
    pairs = counts.near.unstack("family")
    extra = (pairs.trend & ~pairs.rule).groupby(keys).sum().rename("trend_only_near")
    totals = totals.merge(extra, on=keys)
    dest = root / "e212"
    for name, data in [("daily", pd.concat(frames)), ("comparisons", table), ("decisions", totals)]:
        data.to_csv(dest / f"{name}.csv", index=False)
    print(totals.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
