"""Enumerate distinct minimum physical edit locations, marginalizing over feasible suffixes."""
import argparse
from collections import Counter
from math import comb, prod
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e524"))
import support_bound as prior

PROJECT = "e525_minimum_flow_sets"


def prepare(root, seed, stage):
    source = root / "e520_suffix_cost_contrasts" / f"s{seed}"
    logs = pd.read_csv(source / "decisions.csv").query("method=='baseline'")
    cases, plans, full, support = prior.prepare_supported(root, seed, stage, source, logs)
    day, member, code = cases[0][:3]
    menus, flags = [], []
    for world, case in enumerate(cases):
        menu, changes = [], []
        base = plans[world]["flex"]
        for r, choices in enumerate(full[world]):
            if not support[world][r]:
                choices = base[r:r+1]
            t = 15+6*((code[r]-1)//3) if code[r] else 0
            flow = case[5][choices, r, t, 0]
            changes.append(flow != case[5][base[r], r, t, 0])
            menu.append(choices)
        menus.append(menu)
        flags.append(changes)
    eligible = [r for r in range(len(day)) if any(f[r].any() for f in flags)]
    return cases, plans, menus, flags, eligible


def solve_sets(cases, plans, menus, budget):
    found = []
    day, member = cases[0][:2]
    index = {(d, int(m)): r for r, (d,m) in enumerate(zip(day, member))}
    while True:
        value, rows = prior.early.solve(cases, plans, menus, "flex", False, True,
                                        max_changes=budget, exclude=found)
        if value is None:
            return found
        changed = tuple(sorted({index[v["day"], v["member"]] for v in rows if v["flow_changed"]}))
        assert value == budget == len(changed) and changed not in found
        found.append(changed)


def check_singletons(cases, plans, menus, flags, eligible, expected):
    found = set()
    for candidate in eligible:
        subset = [[opts if r == candidate else opts[~flags[w][r]]
                   for r, opts in enumerate(menu)] for w, menu in enumerate(menus)]
        val, _ = prior.early.solve(cases, plans, subset, "flex", False, True)
        if val is not None:
            assert val == 1
            found.add((candidate,))
    assert found == set(expected)


def run(root, seed):
    reference = pd.read_csv(HERE.parent / "e524" / "bounds.csv").query(
        "seed==@seed and free45 and not allow_gap and objective=='flow'").set_index("stage")
    summary, locations, sets, calendars = [], [], [], []
    for stage in ("fit", "check"):
        cases, plans, menus, flags, eligible = prepare(root, seed, stage)
        day, member = cases[0][:2]
        ref = reference.loc[stage]
        budget = int(ref.minimum) if ref.feasible else None
        found = solve_sets(cases, plans, menus, budget)
        assert bool(found) == ref.feasible
        if budget == 1:
            check_singletons(cases, plans, menus, flags, eligible, found)
        counts = Counter(r for positions in found for r in positions)
        assert set(counts) <= set(eligible)
        if ref.feasible:
            assert all(len(s) == budget for s in found)
        ways = comb(len(eligible), budget) if ref.feasible else None
        summary.append(dict(seed=seed, stage=stage, eligible=len(eligible), minimum=budget,
                            possible=ways, successes=len(found), rate=len(found)/ways if ways else None,
                            required=sum(v==len(found) for v in counts.values()), ever=len(counts)))
        for r in eligible:
            locations.append(dict(seed=seed, stage=stage, day=day[r], member=member[r], row=r,
                                  included=counts[r], solutions=len(found)))
        by_calendar = Counter()
        for positions in found:
            signature = tuple(sorted(day[r] for r in positions))
            by_calendar[signature] += 1
            sets.append(dict(seed=seed, stage=stage, rows=" ".join(map(str, positions)),
                             calendar=" ".join(signature)))
        available = Counter(day[r] for r in eligible)
        for signature, wins in by_calendar.items():
            total = prod(comb(available[d], number) for d, number in Counter(signature).items())
            assert 1 <= wins <= total
            calendars.append(dict(seed=seed, stage=stage, calendar=" ".join(signature),
                                  possible=total, successes=wins, rate=wins/total))
        print(seed, stage, "locations", len(found), "/", ways, flush=True)
    dest = root / PROJECT / f"s{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in (("summary", summary), ("locations", locations), ("sets", sets), ("calendars", calendars)):
        pd.DataFrame(rows).to_csv(dest / f"{name}.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=range(10, 15))
    args = p.parse_args()
    if args.seed is not None:
        run(args.root, args.seed)
    else:
        for name in ("summary", "locations", "sets", "calendars"):
            pd.concat([pd.read_csv(args.root / PROJECT / f"s{s}" / f"{name}.csv",
                                   dtype={"rows": str} if name == "sets" else None)
                       for s in range(10, 15)]).to_csv(HERE / f"{name}.csv", index=False)
