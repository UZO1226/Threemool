"""Find achievable calendar outcomes when either of the two clock decisions is fixed."""
import argparse
from itertools import product
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e305"))
from profile_space import HistoricalStudy, WORLDS, by_date, optimize, read_tables, replay_optimum, save_complete

PROJECT = "e312_clock_bounds"
POOLS = ("retain", "second", "first", "both", "all_at_clock")


def action_sets(slots, original):
    fixed = np.eye(22, dtype=bool)[original]
    second, first, all_at_clock = fixed.copy(), fixed.copy(), fixed.copy()
    for i, (slot, code) in enumerate(zip(slots, original, strict=True)):
        assert -1 <= slot <= 6
        if slot < 0:
            assert code == 0
            continue
        immediate = code > 0 and (code - 1) // 3 == slot
        assert immediate or code == 0 or (code - 1) // 3 == slot + 1
        available = [0, *range(1+3*slot, 4+3*slot)]
        later = list(range(4+3*slot, 7+3*slot)) if slot < 6 else []
        all_at_clock[i, available + later] = True
        if immediate:
            first[i] = all_at_clock[i]
        elif later:
            second[i, [0, *later]] = True
    return dict(zip(POOLS, (fixed, second, first, first | second, all_at_clock), strict=True))


def probe():
    slots = [-1, 1, 2, 6]
    original = [0, 5, 0, 0]
    pools = action_sets(slots, original)
    assert np.flatnonzero(pools["second"][2]).tolist() == [0, 10, 11, 12]
    assert np.flatnonzero(pools["first"][1]).tolist() == [0, 4, 5, 6, 7, 8, 9]
    assert pools["both"][3].sum() == 1 and pools["all_at_clock"][3].sum() == 4
    rng = np.random.default_rng(312)
    cost = rng.integers(-4, 5, (2, 4, 22, 4)).astype(float)
    cost[..., 3] *= .02
    cost[:, :, 0] = 0
    vol = np.full((2, 4), 100.)
    for mask in pools.values():
        gains = []
        for ids in product(*(np.flatnonzero(r) for r in mask)):
            eff = cost[:, np.arange(4), ids].mean(axis=1)
            if (eff[:, 1:] <= [0, 0, .05]).all():
                gains.append(min(eff[:, 0]))
        best = optimize(cost, vol, mask, allow_forced=True)
        assert bool(gains) == (best is not None)
        if gains:
            np.testing.assert_allclose(best[3], max(gains), atol=1e-8)


def run(root, seed, stage):
    cell = root / "e310_joint_inspection" / f"s{seed}"
    study = HistoricalStudy(seed, root / PROJECT)
    tables = read_tables(root, seed, stage, False)
    source = by_date(tables)
    days = source["day"]
    np.testing.assert_array_equal(days, study.dates[stage])
    with np.load(cell / f"rules_{stage}.npz") as locked:
        slots = (locked["joint_inspection"][:, 0].astype(int)-1)//3
        np.testing.assert_array_equal(days, locked["day"])
    results, calendar = [], []
    bounds = {}
    for wi, world in enumerate(WORLDS):
        with np.load(cell / stage / world / "joint_inspection.npz") as trace:
            codes = trace["code"][::5]
            np.testing.assert_array_equal(trace["day"], np.repeat(days, 5))
            if wi:
                np.testing.assert_array_equal(original, codes)
            else:
                original = codes.copy()
    masks = action_sets(slots, original)
    for m in ("new_reading", "first_reading", "constant", "retain"):
        for world in WORLDS:
            path = root / "e311_second_observation" / f"s{seed}" / stage / world / (m + ".npz")
            with np.load(path) as trace:
                performed = trace["code"][::5]
                np.testing.assert_array_equal(trace["code"], np.repeat(performed, 5))
                assert masks["second"][np.arange(len(days)), performed].all()
    for pool, mask in masks.items():
        solution = optimize(source["cost"], source["volume"], mask, allow_forced=True)
        pct = np.full(2, np.nan)
        bounds[pool] = -np.inf
        if solution is not None:
            ids, pct, water, bounds[pool] = solution
            assert mask[np.arange(len(days)), ids].all()
            replay_optimum(study, root, seed, stage, pool, tables, ids, pct, water)
            calendar.extend(dict(seed=seed, stage=stage, pool=pool, day=d, clock=t, original=c, selected=k)
                            for d, t, c, k in zip(days, slots, original, ids, strict=True))
        results.append(dict(seed=seed, stage=stage, pool=pool, feasible=solution is not None,
                            raw_pct=pct[0], refit_pct=pct[1], passed=bounds[pool]>0,
                            half_percent=bounds[pool]>=.5))
    for subset, superset in (("retain","first"), ("retain","second"), ("first","both"),
                             ("second","both"), ("both","all_at_clock")):
        assert bounds[subset] <= bounds[superset] + 1e-7
    save_complete(pd.DataFrame(results), study.out / f"{stage}_bounds.csv")
    save_complete(pd.DataFrame(calendar), study.out / f"{stage}_witness.csv")


def summarize(root):
    out = root / PROJECT
    for name in ("bounds", "witness"):
        d = pd.concat([pd.read_csv(out / f"s{seed}" / f"{stage}_{name}.csv")
                       for seed in range(10, 15) for stage in ("fit", "check")], ignore_index=True)
        save_complete(d, out / (name + ".csv"))
    d = pd.read_csv(out / "bounds.csv")
    assert len(d) == 50 and not d.duplicated(["seed", "stage", "pool"]).any()
    summary = d.groupby(["seed","pool"])[["passed","half_percent"]].all().groupby("pool").sum()
    known = pd.read_csv(root / "e310_joint_inspection" / "historical_metrics.csv")
    ref = known.query('method=="joint_inspection"').groupby(["seed", "stage"]).basic.all()
    fixed = d.query('pool=="retain"').set_index(["seed","stage"]).passed
    np.testing.assert_array_equal(ref.sort_index(), fixed.sort_index())
    save_complete(summary.reset_index(), out / "verdict.csv")
    print(summary.to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10,15))
    args = p.parse_args()
    probe()
    if args.seed is None:
        summarize(args.root)
    else:
        for stage in ("fit", "check"):
            run(args.root, args.seed, stage)
