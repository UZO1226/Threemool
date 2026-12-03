"""Bound worst-case mean airflow saving of stationary mixtures of rank policies."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e616 import mixture

OPTIONS = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}
WATER = mixture.part.LIMIT[1:]


def prepare(bank, by_plan):
    matrices, groups = {}, {}
    for key, (frame, delta, base, _) in bank.items():
        parent = frame.parent.fillna(-1).to_numpy(int)
        inactive = delta[parent == -1]
        np.testing.assert_allclose(inactive - inactive[:, :1], 0, atol=1e-10)
        groups[key] = parent if by_plan else np.zeros(len(parent), int)
    labels = np.unique(np.concatenate(list(groups.values())))
    for key, (_, delta, base, _) in bank.items():
        costs = delta.copy() / len(delta)
        costs[..., 0] *= 100 / base[..., 0].mean(axis=0)
        matrices[key] = np.stack([costs[groups[key] == label].sum(axis=0) for label in labels])
    return labels, groups, matrices


def evaluate(costs):
    # Rows are endpoint/metric pairs. Columns are five probabilities per context.
    groups, policies, conditions, metrics = costs.shape
    matrix = costs.reshape(groups * policies, conditions * metrics).T
    equal = np.repeat(np.eye(groups), policies, axis=1)
    air = matrix[::metrics]
    water = matrix.reshape(conditions, metrics, -1)[:, 1:].reshape(-1, matrix.shape[1])
    target = np.tile(WATER, conditions)
    limits = np.r_[np.zeros(conditions), target]
    constraints = np.column_stack((np.vstack((air, water)), np.r_[np.ones(conditions), np.zeros(len(water))]))
    prob = linprog(np.r_[np.zeros(matrix.shape[1]), -1], A_ub=constraints, b_ub=limits,
                   A_eq=np.pad(equal, ((0, 0), (0, 1))), b_eq=np.ones(groups),
                   bounds=[(0, 1)] * matrix.shape[1] + [(None, None)], method="highs-ds", options=OPTIONS)
    # Solve the joint threshold directly with the interior-point method as a second check.
    threshold = linprog(np.zeros(matrix.shape[1]), A_ub=matrix, b_ub=np.tile(mixture.part.LIMIT, conditions),
                        A_eq=equal, b_eq=np.ones(groups), bounds=(0, 1), method="highs-ipm", options=OPTIONS)
    assert prob.status in (0, 2) and threshold.status in (0, 2)
    assert threshold.success == (prob.success and -prob.fun >= .5 - 1e-9)
    if prob.success:
        weights = prob.x[:-1].reshape(groups, policies)
        np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-9, rtol=0)
        return threshold.success, -prob.fun, weights
    return False, np.nan, None


def run(root, pilot):
    seeds = list(range(10, 11 if pilot else 15))
    menus = mixture.part.read(mixture.shortlist.HERE / "menus.csv")
    bank = {}
    for seed in seeds:
        for stage in ("fit", "check"):
            blocks = mixture.load(root, menus, seed, stage)
            bank.update({(seed, stage, world): block for world, block in zip(mixture.WORLDS, blocks)})
    summaries, tables, physical = [], [], []
    passed = {}
    for mode in ("global", "plan"):
        labels, contexts, matrices = prepare(bank, mode == "plan")
        for n in range(1, len(seeds) + 1):
            for subset in combinations(seeds, n):
                keys = [key for key in bank if key[0] in subset]
                for horizon in (2, 3):
                    costs = np.concatenate([matrices[k][:, :, :horizon] for k in keys], axis=2)
                    good, bound, weights = evaluate(costs)
                    passed[mode, subset, horizon] = good
                    ids = dict(mode=mode, seeds="-".join(map(str, subset)), endpoints=horizon)
                    summaries.append(dict(**ids, size=n, water=weights is not None, best_saving=bound, half=good))
                    if weights is None:
                        continue
                    for label, row in zip(labels, weights):
                        tables.append(dict(**ids, plan=label, **{f"p{i}": p for i, p in enumerate(row)}))
                    observed = []
                    for k in keys:
                        _, delta, base, _ = bank[k]
                        p = weights[np.searchsorted(labels, contexts[k])]
                        rows = list(mixture.metric_rows(delta, base, p, dict(seed=k[0], stage=k[1], world=k[2])))
                        observed.extend(rows[:horizon])
                    assert all(row["water"] for row in observed)
                    np.testing.assert_allclose(min(row["saving"] for row in observed), bound, atol=1e-8, rtol=0)
                    physical.extend(ids | row for row in observed)
    for (mode, subset, horizon), good in passed.items():
        if good:
            assert passed["plan", subset, 2]
            assert all(passed[mode, child, horizon] for child in combinations(subset, len(subset)-1) if child)
            assert passed["plan", subset, horizon] and passed[mode, subset, 2]
    result = pd.DataFrame(summaries)
    print(result.groupby(["mode", "endpoints", "size"])[["water", "half"]].sum().to_string(), flush=True)
    if not pilot:
        for name, data in (("bounds", result), ("probabilities", tables), ("metrics", physical)):
            pd.DataFrame(data).to_csv(HERE / f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.root, args.pilot)
