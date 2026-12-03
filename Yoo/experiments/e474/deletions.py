"""Check a single daily aeration assignment against every one- or two-date deletion."""
import argparse
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e472"))
import information as info


def daily_data(cases):
    dates, ids, size = np.unique(cases[0][0], return_inverse=True, return_counts=True)
    assert len(dates) == 12 and (size == 5).all()
    changes, off = [], []
    for day, _, _, _, _, paths, neutral in cases:
        np.testing.assert_array_equal(day, dates[ids])
        for end in (95, 120):
            base = info.assign.raw.measures(neutral[:, :end])
            diff = info.assign.raw.measures(paths[:, :, :end]) - base
            off.append(np.stack([base[ids == i].sum(0) for i in range(len(dates))]))
            changes.append(np.stack([diff[:, ids == i].sum(1) for i in range(len(dates))]))
    return dates, ids, np.stack(changes, axis=2), np.stack(off, axis=1)


def scenarios(changes, off):
    n = len(changes)
    missing = [s for k in range(3) for s in combinations(range(n), k)]
    scenarios = []
    for subset in missing:
        keep = ~np.isin(np.arange(n), subset)
        scale = np.full(off.shape[1:], 1. / (5*keep.sum()))
        scale[:, 0] = 100. / off[keep, :, 0].sum(0)
        scenarios.append(changes * keep[:, None, None, None] * scale)
    return missing, scenarios


def verify(cases, ids, choice, removed, expected):
    keep = ~np.isin(ids, removed)
    measured = []
    for case in cases:
        paths, neutral = case[5:]
        actual = paths[choice[ids[keep]], np.flatnonzero(keep)]
        for end in (95, 120):
            base = info.assign.raw.measures(neutral[keep, :end]).mean(0)
            diff = info.assign.raw.measures(actual[:, :end]).mean(0) - base
            measured.append([100*diff[0]/base[0], *diff[1:]])
    np.testing.assert_allclose(measured, expected, atol=1e-8, rtol=0)


def run(root, smoke):
    old = pd.read_csv(HERE.parent/"e472"/"witness.csv").query("method=='day' and world=='raw'")
    anchor = pd.read_csv(HERE.parent/"e472"/"bounds.csv").query("method=='day'").set_index(["seed","stage"])
    results, subsets, chosen = [], [], []
    for seed in ([10] if smoke else range(10,15)):
        for stage in info.assign.STAGES:
            cases = [info.read(root, seed, stage, w) for w in info.assign.WORLDS]
            dates, ids, changes, off = daily_data(cases)
            missing, costs = scenarios(changes, off)
            rows = np.arange(len(dates))
            saved = old.query("seed==@seed and stage==@stage")
            previous = None
            if len(saved):
                assert (saved.groupby("day").mask.nunique() == 1).all()
                previous = np.searchsorted(info.MASKS, saved.groupby("day")["mask"].first().loc[dates])
            ctx = dict(seed=seed, stage=stage)
            for omit, cost in zip(missing, costs):
                record = dict(**ctx, n_omit=len(omit), removed=" ".join(dates[list(omit)]))
                if previous is not None:
                    value = cost[rows, previous].sum(0)
                    verify(cases, ids, previous, omit, value)
                    record["old_pass"] = (value <= info.LIMIT + 1e-8).all()
                if len(omit) <= 1:
                    alternative = info.feasible(cost, False)
                    record["reassigned_pass"] = alternative is not None
                    if alternative is not None:
                        value = cost[rows, alternative].sum(0)
                        verify(cases, ids, alternative, omit, value)
                        assert (value <= info.LIMIT+1e-8).all()
                subsets.append(record)
            last = True
            for budget in range(3):
                included = [i for i, omit in enumerate(missing) if len(omit) <= budget]
                batch = np.concatenate([costs[i] for i in included], axis=2)
                choice = info.feasible(batch, False)
                passes = choice is not None
                if not passes:
                    choice = info.feasible(batch, True)
                safe = choice is not None
                if budget == 0:
                    assert (passes,safe) == tuple(anchor.loc[(seed,stage), ["passed","safe"]])
                assert last or not passes
                last = passes
                results.append(dict(**ctx, budget=budget, scenarios=len(included), passed=passes, safe=safe))
                if safe:
                    chosen.extend(dict(**ctx,budget=budget,day=d,mask=m) for d,m in zip(dates,info.MASKS[choice]))
                    for i in included:
                        value = costs[i][rows, choice].sum(0)
                        verify(cases, ids, choice, missing[i], value)
                        assert (value[:,1:] <= info.LIMIT[1:]+1e-8).all()
                        if passes:
                            assert (value[:,0] <= info.LIMIT[0]+1e-8).all()
            print(seed, stage, "all deletion conditions checked", flush=True)
    if not smoke:
        for name, records in (("bounds", results), ("subsets", subsets), ("witness", chosen)):
            pd.DataFrame(records).to_csv(HERE/f"{name}.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    run(a.root, a.smoke)
