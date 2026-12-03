"""Increase the nominal high-flow allowance after a frozen first delivery."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e504"))
import daily

info = daily.info
WORLDS = daily.suffix.WORLDS


def menus(parent, cap):
    result = [parent.copy()]
    for limit in range(2, cap+1):
        for suffix in range(8):
            actual = parent % 2
            count = actual.copy()
            for t in range(3):
                add = (count < limit) & bool(suffix & (1 << t))
                actual += (1 << (t+1))*add
                count += add
            result.append(actual)
    arr = np.stack(result, axis=1)
    for r, mask in enumerate(parent):
        expected = {m for m in range(16) if m % 2 == mask % 2 and m.bit_count() <= cap}
        assert set(arr[r]) == expected
    np.testing.assert_array_equal(arr[:, :9], [daily.suffix.options(int(m), 1, False) for m in parent])
    return arr


def day_possible(costs):
    # Remove repeated records within each member before enumerating member tuples.
    unique = [np.unique(row[..., 1:], axis=0) for row in costs]
    left = (unique[0][:, None] + unique[1]).reshape(-1, 4, 3)
    for i, j, k in product(unique[2], unique[3], unique[4]):
        if ((left+i+j+k <= info.LIMIT[1:]+1e-9).all(axis=(1, 2))).any():
            return True
    return False


def run(root, seed, stage):
    cases, parents = [], []
    for world in WORLDS:
        case = info.read(root, seed, stage, world, masks=np.arange(16))
        with np.load(root / "e496_cross_policy_costs" / f"s{seed}" / f"{stage}_{world}_close.npz") as f:
            parents.append(f["mask"])
            for col, ref in zip(("day", "member"), case[:2]):
                np.testing.assert_array_equal(f[col], ref)
            np.testing.assert_array_equal(case[5][parents[-1], np.arange(len(case[0]))], f["trace"])
        cases.append(case)
    for a, b in zip(cases[0][:3], cases[1][:3]):
        np.testing.assert_array_equal(a, b)
    day, member, code = cases[0][:3]
    dates = np.unique(day)
    rows = np.arange(len(day))
    ref = pd.read_csv(HERE.parent / "e504" / "bounds.csv").query("seed==@seed and stage==@stage and mode=='water'").iloc[0]
    data, dates_out, witness = [], [], []
    last_forced = np.ones(len(dates), bool)
    last_min = np.inf
    for cap in (2, 3, 4):
        options = [menus(p, cap) for p in parents]
        # Two common instructions equivalent everywhere define one assignment option.
        _, first = np.unique(np.concatenate(options).T, axis=0, return_index=True)
        options = [v[:, np.sort(first)] for v in options]
        effects = np.concatenate([case[4][rows[:, None], opt] for case, opt in zip(cases, options)], axis=2)
        forced = []
        for date in dates:
            rr = np.flatnonzero(day == date)
            np.testing.assert_array_equal(member[rr], np.arange(5))
            forced.append(not day_possible(len(dates)*effects[rr]))
        forced = np.array(forced)
        sol = daily.solve(effects, day, [1, 2, 3], forced)
        score = int(sol[1].sum()) if sol is not None else np.inf
        assert (forced <= last_forced).all() and score <= last_min
        last_forced, last_min = forced, score
        if cap == 2:
            assert (sol is not None) == ref.feasible and forced.sum() == ref.unavoidable
            if sol is not None:
                assert score == ref.minimum
        tag = dict(seed=seed, stage=stage, cap=cap)
        data.append(dict(**tag, feasible=sol is not None, unavoidable=int(forced.sum()),
                         minimum=score if sol is not None else None))
        for di, date in enumerate(dates):
            dates_out.append(dict(**tag, day=date, unavoidable=forced[di],
                                  exception=sol[1][di] if sol is not None else None))
        if sol is None:
            continue
        choice, exc = sol
        physical_exc = np.zeros(len(dates), bool)
        for wi, (case, opt, parent) in enumerate(zip(cases, options, parents)):
            picked = opt[rows, choice]
            trace = case[5][picked, rows]
            release = np.where(code > 0, 15+6*((code-1)//3), 120)
            first_part = np.arange(120) < release[:, None]
            np.testing.assert_array_equal(trace[first_part], case[5][parent, rows][first_part])
            for r, mask in enumerate(picked):
                witness.append(dict(**tag, world=WORLDS[wi], day=day[r], member=member[r], parent=parent[r],
                                    instruction=np.sort(first)[choice[r]], mask=mask))
            for ei, end in enumerate((95, 120)):
                a, b = [info.assign.raw.measures(v[:, :end]) for v in (trace, case[6])]
                d = a-b
                avg = d.mean(0)
                avg[0] *= 100/b[:, 0].mean()
                np.testing.assert_allclose(avg, effects[rows, choice, wi*2+ei].sum(0), rtol=0, atol=1e-8)
                assert (avg <= info.LIMIT+1e-8).all()
                for di, date in enumerate(dates):
                    physical_exc[di] |= (d[day == date, 1:].mean(0) > info.LIMIT[1:]+1e-9).any()
        np.testing.assert_array_equal(physical_exc, exc)
    print(seed, stage, [(d["cap"], d["minimum"]) for d in data], flush=True)
    return data, dates_out, witness


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    tables = ([], [], [])
    for seed in ([12] if args.pilot else range(10, 15)):
        for stage in (("check",) if args.pilot else ("fit", "check")):
            for dst, part in zip(tables, run(args.root, seed, stage)):
                dst.extend(part)
    if not args.pilot:
        for name, records in zip(("bounds", "dates", "witness"), tables):
            pd.DataFrame(records).to_csv(HERE / f"{name}.csv", index=False)
