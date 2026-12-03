"""Couple only the first physical flow direction across seeds and plant worlds."""
import argparse
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e625 import first


def load(root, stage, seeds):
    cases = {}
    for seed in seeds:
        for world in ("raw", "refit"):
            with np.load(root/first.prefix.PROJECT/f"s{seed}"/f"{stage}_{world}.npz") as f:
                d, m, code = f["day"], f["member"], f["code"]
                tr, base = f["original"], f["neutral"]
            t = np.where(code, 15+6*((code-1)//3), 0)
            flow = tr[:, np.arange(len(d)), t, 0].T
            assert all(len(np.unique(row)) <= 2 for row in flow)
            terms = first.prefix.step.capacity.contributions(tr, base).reshape(len(d), tr.shape[0], 8)
            cases[seed, world] = (d, m, flow, terms, tr, base)
    return cases


def solve(cases, mode):
    cols, rows, vals = [], [], []
    lower, upper = [], []
    options, shared = {}, {}
    variable_count = 0

    def add(indices, values, lo, hi):
        rows.extend([len(lower)] * len(indices))
        cols.extend(indices)
        vals.extend(values)
        lower.append(lo)
        upper.append(hi)

    for key, (day, member, flow, cost, _, _) in cases.items():
        all_vars, all_costs = [], []
        for r, (d, m) in enumerate(zip(day, member)):
            higher = flow[r] > flow[r].min()
            _, ranks = np.unique(np.column_stack((cost[r], higher)), axis=0, return_index=True)
            distinct = higher.any()
            if distinct and mode in ("low", "high"):
                ranks = ranks[higher[ranks] == (mode == "high")]
            variables = np.arange(variable_count, variable_count+len(ranks))
            variable_count += len(ranks)
            add(variables, np.ones(len(ranks)), 1, 1)
            if distinct and mode in ("day", "member"):
                group = (d, m) if mode == "member" else d
                if group not in shared:
                    shared[group] = variable_count
                    variable_count += 1
                add([*variables[higher[ranks]], shared[group]], [*np.ones(higher[ranks].sum()), -1], 0, 0)
            options[(*key, r)] = variables, ranks
            all_vars.extend(variables)
            all_costs.extend(cost[r, ranks])
        for term, limit in zip(np.asarray(all_costs).T, [-.5, 0, 0, .05]*2):
            add(all_vars, term, -np.inf, limit)
    matrix = coo_matrix((vals, (rows, cols)), shape=(len(lower), variable_count)).tocsr()
    result = milp(np.zeros(variable_count), integrality=np.ones(variable_count), bounds=Bounds(0, 1),
                  constraints=LinearConstraint(matrix, lower, upper), options={"mip_rel_gap": 0})
    assert result.status in (0, 2), result.message
    if result.status == 2:
        return None
    x = np.rint(result.x)
    assert np.max(abs(x-result.x)) < 1e-6
    assert (matrix@x <= np.array(upper)+1e-8).all() and (matrix@x >= np.array(lower)-1e-8).all()
    picked = {}
    for key, (variables, ranks) in options.items():
        flag = x[variables] > 0
        assert flag.sum() == 1
        picked[key] = int(ranks[flag][0])
    return picked


def audit(cases, selected, mode, stage):
    paths, endpoints = [], []
    for (seed, world), (day, member, flow, _, tr, base) in cases.items():
        rr = np.arange(len(day))
        ranks = np.array([selected[seed, world, r] for r in rr])
        live = np.ptp(flow, axis=1) > 0
        high = flow[rr, ranks] > flow.min(axis=1)
        for r in rr:
            paths.append(dict(stage=stage, mode=mode, seed=seed, world=world, day=day[r],
                              member=member[r], rank=ranks[r], two_flows=live[r], high=high[r]))
        for end in first.ENDS:
            neutral = first.costs(base, end).mean(axis=0)
            delta = first.costs(tr[ranks, rr], end).mean(axis=0)-neutral
            saving = -100*delta[0]/neutral[0]
            assert saving >= .5-1e-8 and (delta[1:] <= np.array([0, 0, .05])+1e-8).all()
            endpoints.append(dict(stage=stage, mode=mode, seed=seed, world=world, end=end,
                                  saving=saving) | dict(zip(first.FIELDS, delta)))
    live = pd.DataFrame(paths).query("two_flows")
    if mode in ("low", "high"):
        assert (live.high == (mode=="high")).all()
    if mode in ("day", "member"):
        keys = ["day", "member"] if mode == "member" else ["day"]
        assert (live.groupby(keys).high.nunique() == 1).all()
    return paths, endpoints


def run(root, pilot):
    prev = pd.read_csv(HERE.parent/"e636/by_seed.csv").query("locked==0 and joint")
    seeds = [11] if pilot else sorted(prev.seed)
    assert pilot or seeds == [10, 11, 12, 14]
    constants = pd.read_csv(first.HERE/"bounds.csv").query("not correction and region=='all'")
    constants = constants[constants.seed.isin(seeds)]
    bounds, paths, endpoints = [], [], []
    for stage in ("fit", "check"):
        cases = load(root, stage, seeds)
        flags = {}
        for mode in ("low", "high", "day", "member", "free"):
            picked = solve(cases, mode)
            flags[mode] = picked is not None
            bounds.append(dict(stage=stage, mode=mode, seeds="|".join(map(str, seeds)), feasible=flags[mode]))
            if picked is not None:
                choice, costs = audit(cases, picked, mode, stage)
                paths.extend(choice)
                endpoints.extend(costs)
            print(stage, mode, flags[mode], flush=True)
        assert max(flags["low"], flags["high"]) <= flags["day"] <= flags["member"] <= flags["free"]
        for mode in ("low", "high"):
            ref = constants[(constants.method == mode) & (constants.stage == stage)]
            assert len(ref) == len(seeds)*2 and flags[mode] == ref.locked_possible.all()
        assert flags["free"] == prev.set_index("seed").loc[seeds, stage].all()
    if not pilot:
        cases = load(root, "fit", seeds)
        viable = {(): True}
        groups = []
        for size in range(1, len(seeds)+1):
            for subset in combinations(seeds, size):
                part = {key: value for key, value in cases.items() if key[0] in subset}
                picked = solve(part, "member")
                possible = picked is not None
                parents_ok = all(viable[parent] for parent in combinations(subset, size-1))
                assert parents_ok or not possible
                viable[subset] = possible
                if possible:
                    audit(part, picked, "member", "fit")
                groups.append(dict(seeds="|".join(map(str, subset)), feasible=possible,
                                   minimal_conflict=parents_ok and not possible))
        prior = next(r for r in bounds if r["stage"] == "fit" and r["mode"] == "member")
        assert viable[tuple(seeds)] == prior["feasible"]
        pd.DataFrame(groups).to_csv(HERE/"subsets.csv", index=False)
    if not pilot:
        for name, records in (("bounds", bounds), ("witness", paths), ("metrics", endpoints)):
            pd.DataFrame(records).to_csv(HERE/f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.root, args.pilot)
