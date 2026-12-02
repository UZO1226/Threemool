"""Certify attainable endpoint savings on matched finite plant trajectories."""
import argparse
import importlib.util
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("branch_report", HERE.parent / "e339/report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)
ENDS = (95, 120)
LIMIT = np.array([0., 0., 0., .05])


def optimize(cost):
    # Per-group contributions to the period mean, shaped group x choice x endpoint x measure.
    groups, actions, endpoints, measures = cost.shape
    assert measures == 4 and np.isfinite(cost).all()
    n = groups * actions
    choose_one = np.column_stack((np.repeat(np.eye(groups), actions, axis=1), np.zeros(groups)))
    rows = cost.reshape(n, -1).T
    air = np.tile([1., 0., 0., 0.], endpoints)
    caps = np.tile(LIMIT, endpoints)
    constraints = [LinearConstraint(choose_one, 1, 1),
                   LinearConstraint(np.column_stack((rows, air)), -np.inf, caps)]
    bounds = Bounds(np.r_[np.zeros(n), -np.inf], np.r_[np.ones(n), np.inf])
    objective = np.r_[np.zeros(n), -1.]
    lp = milp(objective, bounds=bounds, constraints=constraints)
    if lp.status == 2:
        return None, None, None
    assert lp.success, lp.message
    result = milp(objective, bounds=bounds, constraints=constraints,
                  integrality=np.r_[np.ones(n), 0], options={"mip_rel_gap": 1e-9})
    if result.status == 2:
        return -lp.fun, None, None
    assert result.success, result.message
    pick = result.x[:n].reshape(groups, actions).argmax(axis=1)
    summed = cost[np.arange(groups), pick].sum(axis=0)
    score = -summed[:, 0].max()
    assert (summed[:, 1:] <= LIMIT[1:] + 1e-8).all()
    np.testing.assert_allclose(score, -result.fun, rtol=0, atol=1e-7)
    assert score <= -lp.fun + 1e-7
    return -lp.fun, score, pick


def test_solver():
    rng = np.random.default_rng(341)
    for trial in range(12):
        costs = rng.integers(-2, 3, (3, 3, 2, 4)).astype(float)
        if trial == 0:
            costs[..., 1] = 1
        possible = []
        for picks in product(range(3), repeat=3):
            totals = costs[np.arange(3), picks].sum(axis=0)
            if (totals[:, 1:] <= LIMIT[1:]).all():
                possible.append(-totals[:, 0].max())
        _, score, _ = optimize(costs)
        assert (score is None) == (not possible)
        if possible:
            np.testing.assert_allclose(score, max(possible), atol=1e-7)


def load_cell(root, seed, stage, world):
    cell = Path(f"s{seed}") / stage / world
    with np.load(root / "e339_last_delivery" / cell / "alternatives.npz") as data:
        paths, day, member = (data[k] for k in ("paths", "day", "member"))
    with np.load(root / "e325_overnight" / cell / "neutral.npz") as data:
        np.testing.assert_array_equal(day, data["day"])
        np.testing.assert_array_equal(member, data["member"])
        neutral = np.stack([data[k] for k in ("air", "nh4", "max_do")], axis=-1)
    assert len(set(zip(day, member))) == 60 and paths.shape == (5, 60, 120, 3)
    return day, member, paths, neutral, contributions(paths, neutral)


def contributions(paths, neutral):
    values = []
    for end in ENDS:
        base = report.physical(neutral, end)
        delta = report.physical(paths, end) - base
        delta[..., 0] *= 100 / base[:, 0].mean()
        values.append(delta.transpose(1, 0, 2) / len(neutral))
    return np.stack(values, axis=2)


def evaluate(cells, mode, key, tables):
    bounds, witness, metrics, minima = tables
    day, member = next(iter(cells.values()))[:2]
    for data in cells.values():
        np.testing.assert_array_equal(day, data[0])
        np.testing.assert_array_equal(member, data[1])
    _, groups = np.unique(day, return_inverse=True)
    if mode in ("free", "paired_member"):
        groups = np.arange(len(day))
    by_world = []
    for world, data in cells.items():
        group_cost = np.stack([data[-1][groups == g].sum(axis=0) for g in np.unique(groups)])
        by_world.append(group_cost)
        best_single = group_cost.min(axis=1).sum(axis=0)
        for end, values in zip(ENDS, best_single):
            minima.append(dict(**key, mode=mode, world=world, end=end, **dict(zip(
                ("min_air_change_pct","min_nh_minutes","min_do_minutes","min_mean_nh"), values))))
    lp, score, picks = optimize(np.concatenate(by_world, axis=2))
    bounds.append(dict(**key, mode=mode, worlds="+".join(cells), lp=lp, exact=score,
                       feasible=score is not None, positive=score is not None and score > 1e-8,
                       half=score is not None and score >= .5 - 1e-8))
    if picks is None:
        return
    indices = picks[groups]
    scores = []
    for world, (_, _, paths, neutral, _) in cells.items():
        selected = paths[indices, np.arange(len(day))]
        for d, m, action in zip(day, member, indices):
            witness.append(dict(**key, mode=mode, world=world, day=d, member=m, action=action))
        for end in ENDS:
            def measure(trace):
                air, nh, do = trace[:, :end].transpose(2, 0, 1)
                return np.array([air.sum() * .25 / len(day), (nh > 4).sum() * 15 / len(day),
                                 (do > 2).sum() * 15 / len(day), nh.mean()])
            base = measure(neutral)
            diff = measure(selected) - base
            pct = -100 * diff[0] / base[0]
            assert (diff[1:] <= LIMIT[1:] + 1e-9).all()
            scores.append(pct)
            metrics.append(dict(**key, mode=mode, world=world, end=end, saving_pct=pct,
                                **dict(zip(report.MEASURES, diff))))
    np.testing.assert_allclose(min(scores), score, rtol=0, atol=1e-8)


def run(root):
    test_solver()
    tables = ([], [], [], [])
    for seed in range(10, 15):
        for stage in ("fit", "check"):
            key = dict(seed=seed, stage=stage)
            cells = {w: load_cell(root, seed, stage, w) for w in ("raw", "refit")}
            for w in cells:
                evaluate({w: cells[w]}, "free", key, tables)
            evaluate(cells, "calendar", key, tables)
    for name, rows in zip(("bounds", "witness", "metrics", "minima"), tables):
        pd.DataFrame(rows).to_csv(HERE / f"{name}.csv", index=False)
    bounds = pd.DataFrame(tables[0])
    seeds = bounds.groupby(["mode", "seed", "stage"])[["feasible", "positive", "half"]].all()
    seeds.to_csv(HERE / "by_seed.csv")
    print(seeds.groupby(["mode", "seed"]).all().groupby("mode").sum())
    print(seeds.groupby(["mode", "stage"]).sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
