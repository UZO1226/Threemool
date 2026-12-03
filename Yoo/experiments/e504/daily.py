"""Minimize the number of deteriorating dates behind a period-feasible shared plan."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e499"))
import suffix

info = suffix.info
MODES = {"nh": [1], "do": [2], "water": [1, 2, 3]}


def solve(cost, day, axes, forced):
    n, k, conditions, _ = cost.shape
    dates = np.unique(day)
    nd = len(dates)
    length = n*k + nd
    loss = np.r_[np.zeros(n*k), np.ones(nd)]
    matrix, lower, upper = [], [], []

    def add(row, lb, ub):
        matrix.append(row)
        lower.append(lb)
        upper.append(ub)

    for r in range(n):
        row = np.zeros(length)
        row[r*k:(r+1)*k] = 1
        add(row, 1, 1)
    for c in range(conditions):
        for j, limit in enumerate(info.LIMIT):
            add(np.r_[cost[:, :, c, j].ravel(), np.zeros(nd)], -np.inf, limit)
    for di, date in enumerate(dates):
        rr = np.flatnonzero(day == date)
        for c in range(conditions):
            for j in axes:
                cap = info.LIMIT[j]
                costs = cost[rr, :, c, j]*nd
                row = np.zeros(length)
                row[:n*k].reshape(n, k)[rr] = costs
                row[n*k+di] = -max(0., costs.max(1).sum()-cap)
                add(row, -np.inf, cap)
    constraint = LinearConstraint(csr_matrix(matrix), lower, upper)
    res = milp(loss, integrality=np.ones(length),
               bounds=Bounds(np.r_[np.zeros(n*k), forced], 1), constraints=constraint,
               options={"mip_rel_gap": 0.})
    if res.status == 2:
        return None
    assert res.success and abs(res.mip_dual_bound-res.fun) < 1e-6, res.message
    choice = np.rint(res.x[:n*k].reshape(n, k)).astype(int)
    assert (choice.sum(1) == 1).all()
    return choice.argmax(1), np.rint(res.x[n*k:]).astype(bool)


def run(root, seed, stage):
    e499 = pd.read_csv(HERE.parent / "e499" / "bounds.csv").query(
        "seed==@seed and stage==@stage and locked==1 and not preserve and mode=='paired'")
    assert len(e499) == 1
    reference = e499.passed.item()
    cases, idx, transformed = [], [], []
    for world in suffix.WORLDS:
        case, menus = suffix.revision.read(root, seed, stage, world)
        parent = menus["sources"][:, 0]
        codes = np.array([suffix.options(int(m), 1, False) for m in parent])
        ix = np.searchsorted(info.MASKS, codes)
        np.testing.assert_array_equal(info.MASKS[ix[:, 0]], parent)
        cases.append(case)
        idx.append(ix)
        transformed.append(case[4][np.arange(len(ix))[:, None], ix])
    for first, second in zip(cases[0][:3], cases[1][:3]):
        np.testing.assert_array_equal(first, second)
    day, member = cases[0][:2]
    cost = np.concatenate(transformed, axis=2)
    dates = np.unique(day)
    assert len(dates) == 12
    all_choices = np.array(list(product(range(cost.shape[1]), repeat=5)))
    unavoidable = {mode: [] for mode in MODES}
    for date in dates:
        rr = np.flatnonzero(day == date)
        np.testing.assert_array_equal(member[rr], np.arange(5))
        local = cost[rr, all_choices].sum(1)*len(dates)
        for mode, axes in MODES.items():
            feasible = (local[:, :, axes] <= info.LIMIT[axes]+1e-9).all(axis=(1, 2))
            unavoidable[mode].append(not feasible.any())
    bounds, witness, daily = [], [], []
    for mode, axes in MODES.items():
        forced = np.array(unavoidable[mode])
        out = solve(cost, day, axes, forced)
        assert (out is not None) == reference
        label = dict(seed=seed, stage=stage, mode=mode)
        bounds.append(dict(**label, feasible=reference, unavoidable=int(forced.sum()),
                           minimum=int(out[1].sum()) if reference else None))
        if not reference:
            continue
        choices, exceptions = out
        violation = np.zeros(len(dates), bool)
        for wi, (world, case) in enumerate(zip(suffix.WORLDS, cases)):
            rows = np.arange(len(day))
            picked = idx[wi][rows, choices]
            actual = case[5][picked, rows]
            for r in rows:
                witness.append(dict(**label, world=world, day=day[r], member=member[r],
                                    action=choices[r], mask=info.MASKS[picked[r]]))
            for ei, end in enumerate((95, 120)):
                a, b = [info.assign.raw.measures(v[:, :end]) for v in (actual, case[6])]
                delta = a-b
                avg = delta.mean(0)
                avg[0] *= 100/b[:, 0].mean()
                assert (avg <= info.LIMIT+1e-8).all()
                np.testing.assert_allclose(avg, cost[rows, choices, wi*2+ei].sum(0), atol=1e-8)
                for di, date in enumerate(dates):
                    value = delta[day == date].mean(0)
                    violation[di] |= (value[axes] > info.LIMIT[axes]+1e-9).any()
                    daily.append(dict(**label, world=world, end=end, day=date, air_m3=value[0],
                                      nh_min=value[1], do_min=value[2], mean_nh=value[3],
                                      unavoidable=forced[di], exception=exceptions[di]))
        np.testing.assert_array_equal(exceptions, violation)
        assert (exceptions >= forced).all()
    print(seed, stage, [(r["mode"], r["minimum"]) for r in bounds], flush=True)
    return bounds, witness, daily


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    records = ([], [], [])
    for seed in ([10] if args.pilot else range(10, 15)):
        for stage in (("fit",) if args.pilot else ("fit", "check")):
            for dest, result in zip(records, run(args.root, seed, stage)):
                dest.extend(result)
    if not args.pilot:
        for name, data in zip(("bounds", "witness", "daily"), records):
            pd.DataFrame(data).to_csv(HERE / f"{name}.csv", index=False)
