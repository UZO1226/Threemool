"""Audit learned water constraints and compute paired cross-period success from episode totals."""
import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd

COORDS = ["bias", "pc1", "pc2"]


def read_scores(folder, stage, world, coords):
    # File metadata determine equality; do not depend on execution order or float filenames.
    for path in (folder / stage / world).glob("*.npz"):
        with np.load(path) as f:
            if not np.array_equal(f["theta"], coords):
                continue
            days = np.unique(f["day"])
            ids = pd.MultiIndex.from_arrays((f["day"], f["member"]), names=["day", "member"])
            assert ids.is_unique and len(ids) == 5 * len(days)
            observed = pd.DataFrame(f["outcomes"], index=ids, columns=["air", "nh", "do"])
            assert np.isfinite(observed).all().all()
            assert observed.air.between(0, 9000 * 23.75).all()
            assert observed[["nh", "do"]].isin(np.arange(0, 1440, 15)).all().all()
            rows = observed.groupby("day").mean()
            if stage in ("early", "late"):
                assert len(days) == 40
                rows = rows.iloc[20:]
            else:
                assert len(days) == 12
            return rows
    raise ValueError(f"Missing {stage} {world} {coords} in {folder}")


def check_optimum(gain, costs, theta):
    """Enumerate vertices in (three model coordinates, worst-model gain)."""
    signs = np.array(list(product((-1., 1.), repeat=3)))
    planes = np.vstack([np.column_stack([signs, np.zeros(len(signs))]),
                        np.column_stack([-gain, np.ones(2)]),
                        np.column_stack([costs, np.zeros(len(costs))])])
    rhs = np.r_[np.ones(len(signs)), np.zeros(2 + len(costs))]
    optimum = 0.
    for active in combinations(range(len(rhs)), 4):
        rows = list(active)
        system = planes[rows]
        if np.linalg.matrix_rank(system) < 4:
            continue
        vertex = np.linalg.solve(system, rhs[rows])
        if np.all(planes @ vertex <= rhs + 1e-8):
            optimum = max(optimum, vertex[-1])
    observed = np.r_[theta, (gain @ theta).min()]
    assert (planes @ observed - rhs).max() <= 1e-7
    np.testing.assert_allclose(observed[-1], optimum, atol=1e-7, rtol=0)


def check_backtracking(folder, method, initial, adopted):
    initial = np.asarray(initial)
    expected = np.zeros(3)
    attempted = []
    base = {world: read_scores(folder, "check", world, np.zeros(3)) for world in ("raw", "refit")}
    for scale in ((1., .5, .25) if initial.any() else ()):
        difference = {world: (read_scores(folder, "check", world, scale * initial) - days).mean()
                      for world, days in base.items()}
        passed = all(d.air < 0 and (method == "air_only" or max(d.nh, d.do) <= 1e-7)
                     for d in difference.values())
        attempted.extend((scale, world, *values, passed) for world, values in difference.items())
        if passed:
            expected = scale * initial
            break
    np.testing.assert_array_equal(adopted, expected)
    log = pd.read_csv(folder / "backtracking.csv").query("method == @method").reset_index(drop=True)
    assert len(log) == len(attempted)
    for row, (scale, world, air, nh, do, accepted) in zip(log.itertuples(), attempted):
        assert row.scale == scale and row.world == world and row.accepted == accepted
        np.testing.assert_allclose([row.air, row.nh, row.do], [air, nh, do], rtol=0, atol=1e-7)


def report(out):
    tables, selections = [], []
    for seed in range(10, 15):
        folder = out / f"s{seed}"
        weights = pd.read_csv(folder / "weights.csv", float_precision="round_trip")
        with np.load(folder / "fit.npz") as f:
            assert max(f["fit_days"]) < min(f["check_days"])
            jac = f["jac"]
            training_gains = -100 * jac[:, 0] / f["base"][:, 0, None]
            for j, world in enumerate(("raw", "refit")):
                for k, axis in enumerate(np.eye(3)):
                    plus = read_scores(folder, "fit", world, axis)
                    minus = read_scores(folder, "fit", world, -axis)
                    np.testing.assert_allclose((plus - minus).mean().to_numpy()/2, jac[j, :, k], atol=1e-8, rtol=0)
        metrics = pd.read_csv(folder / "metrics.csv")
        for row in weights.itertuples():
            theta = [getattr(row, key) for key in COORDS]
            initial = [getattr(row, "initial_" + key) for key in COORDS]
            assert sum(abs(v) for v in theta) <= 1 + 1e-9
            costs = jac[:, 1:].reshape(4, 3) if row.method == "separate" else np.empty((0, 3))
            check_optimum(training_gains, costs, initial)
            check_backtracking(folder, row.method, initial, theta)
            for period in ("early", "late"):
                for world in ("raw", "refit"):
                    base = read_scores(folder, period, world, np.zeros(3))
                    new = read_scores(folder, period, world, theta)
                    pd.testing.assert_index_equal(base.index, new.index)
                    delta = (new - base).mean()
                    gain = -100 * delta.air / base.air.mean()
                    actual = metrics.loc[(metrics.period == period) & (metrics.world == world)
                                         & (metrics.method == row.method)]
                    assert len(actual) == 1
                    np.testing.assert_allclose(actual[["air","nh","do","saving_pct"]].iloc[0],
                                               [*delta, gain], rtol=0, atol=1e-7)
                    assert actual.passed.item() == (gain >= .5 and max(delta.nh, delta.do) <= 1e-7)
        tables.append(metrics)
        selections.append(weights.assign(seed=seed))
    all_scores = pd.concat(tables, ignore_index=True)
    ok = all_scores.groupby(["seed", "method"]).passed.all().unstack()
    pure = all_scores.query("method == 'air_only'").groupby("seed")[["nh","do"]].max().max(axis=1)
    ok["air_only_increases_violation"] = pure > 1e-7
    ok["additional_evidence"] = ok.separate & ok.air_only_increases_violation
    ok.to_csv(out / "verdict.csv")
    all_scores.to_csv(out / "metrics.csv", index=False)
    pd.concat(selections, ignore_index=True).to_csv(out / "weights.csv", index=False)
    print(ok)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    report(parser.parse_args().out)
