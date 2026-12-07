"""Test exact feasibility of a common binary continuation at both endpoints."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

HERE = Path(__file__).resolve().parent
COSTS = ["delta_air","nh","do","mean_nh"]


def solve(group, common, air_only=False):
    frame = group.copy()
    frame["key"] = frame.day if common else frame.day + "_" + frame.member.astype(str)
    keys = sorted(frame.key.unique())
    limits, matrix = [], []
    for _, g in frame.groupby(["seed","world","end"]):
        for k in COSTS[:1] if air_only else COSTS:
            scale = g.baseline_air.mean()/100 if k=="delta_air" else 1.
            bound = {"delta_air":-.5,"nh":0.,"do":0.,"mean_nh":.05}[k]
            single = g["single_"+k].mean()/scale
            extra = g.groupby("key")["extra_"+k].sum().reindex(keys,fill_value=0)/len(g)/scale
            matrix.append(extra.to_numpy())
            limits.append(bound-single)
    A, b = np.stack(matrix), np.array(limits)
    ans = milp(np.zeros(len(keys)), integrality=np.ones(len(keys)), bounds=Bounds(0,1),
               constraints=LinearConstraint(A,-np.inf,b+1e-9), options={"mip_rel_gap":0.0})
    if ans.status==2:
        return False, []
    if not ans.success:
        raise RuntimeError(ans.message)
    x = np.rint(ans.x)
    assert np.max(A@x-b) <= 2e-7
    # Reconstruct the outcome directly from complete branch costs.
    f = frame.copy()
    selected = f.key.isin(np.array(keys)[x.astype(bool)])
    for k in COSTS:
        f[k] = np.where(selected, f[k], f["single_"+k])
    stats = f.groupby(["seed","world","end"])[COSTS+["baseline_air"]].mean()
    assert (-100*stats.delta_air/stats.baseline_air >= .5-2e-7).all()
    if not air_only:
        assert (stats.nh <= 2e-7).all() and (stats["do"] <= 2e-7).all() and (stats.mean_nh <= .05+2e-7).all()
    return True, np.array(keys)[x.astype(bool)].tolist()


def relaxed(group):
    matrix, rhs = [], []
    for _, rows in group.groupby("end"):
        rows = rows.sort_values(["day","member"])
        for k, limit in zip(COSTS, [-.5, 0., 0., .05]):
            denom = rows.baseline_air.sum()/100 if k == "delta_air" else len(rows)
            matrix.append(rows["extra_"+k].to_numpy()/denom)
            rhs.append(limit - rows["single_"+k].sum()/denom + 1e-8)
    result = linprog(np.zeros(len(rows)), A_ub=matrix, b_ub=rhs, bounds=(0,1), method="highs")
    if result.status not in (0,2):
        raise RuntimeError(result.message)
    return result.success


def main(root):
    results, calendars, relaxation = [], [], []
    seeds = range(10,15)
    for part in ("early","late"):
        data = pd.concat([pd.read_csv(root/"e715_response_branches"/f"s{s}"/f"{part}.csv") for s in seeds])
        if part=="early":
            data = data[data.day.isin(sorted(data.day.unique())[20:])]
        for (seed,world),g in data.groupby(["seed","world"]):
            relaxation.append(dict(period=part,world=world,seed=seed,fractional_feasible=relaxed(g)))
            for air_only in (True,False):
                passed, keys = solve(g,False,air_only)
                results.append(dict(period=part,seed=seed,world=world,air_only=air_only,passed=passed,
                                    chosen_keys=" ".join(keys)))
        for subset in combinations(seeds,4):
            passed, keys = solve(data[data.seed.isin(subset)],True)
            calendars.append(dict(period=part,seeds=" ".join(map(str,subset)),passed=passed,days=" ".join(keys)))
    pd.DataFrame(relaxation).to_csv(HERE/"relaxation.csv",index=False)
    paths = pd.DataFrame(results)
    paths.to_csv(HERE/"individual.csv",index=False)
    calendar = pd.DataFrame(calendars)
    calendar.to_csv(HERE/"common_dates.csv",index=False)
    print(paths.groupby(["period","world","air_only"]).passed.sum())
    print("seeds feasible under all scenarios",paths[~paths.air_only].groupby("seed").passed.all().to_dict())
    print("shared four-seed calendars", calendar.groupby("seeds").passed.all().sum())


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    main(cli.parse_args().root)
