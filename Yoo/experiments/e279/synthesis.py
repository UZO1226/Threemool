"""Construct and test one constrained combination of deterministic output heads."""
import argparse
import fcntl
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e278"))
from report import fit_means
from search import (HistoricalStudy, LEVEL_LIMIT, WORLDS, check_direction, choose, evaluate, measure, proposals,
                    publish, save_complete, set_direction, shared_originals)
from update import reuse_rollouts

ARMS = ("combined", "reflected")
TOL = 1e-7


def fit_mixture(costs):
    """First row is the baseline. Certify the max-min air gain against its LP dual."""
    assert costs.ndim == 3 and costs.shape[1:] == (2, 4) and np.isfinite(costs).all()
    baseline = costs[0]
    best, _, gains = choose(baseline, costs)
    single = best if best >= 0 else 0
    diffs = costs - baseline
    n = len(costs)
    budget = np.tile([0., 0., LEVEL_LIMIT], 2)
    constraints = np.vstack([np.column_stack([-gains.T, np.ones(2)]),
                             np.column_stack([diffs[:, :, 1:].reshape(n, 6).T, np.zeros(6)])])
    rhs = np.r_[0., 0., budget]
    equality = np.r_[np.ones(n), 0.]
    objective = np.r_[np.zeros(n), -1.]
    result = linprog(objective, A_ub=constraints, b_ub=rhs, A_eq=equality[None], b_eq=[1.],
                     bounds=[(0., None)] * n + [(None, None)], method="highs-ds")
    if not result.success:
        raise RuntimeError(result.message)
    multipliers = result.ineqlin.marginals
    nu = result.eqlin.marginals.item()
    residual = objective - constraints.T @ multipliers - equality * nu
    assert multipliers.max() <= TOL and residual[:-1].min() >= -TOL and abs(residual[-1]) <= TOL
    upper = -(rhs @ multipliers + nu)
    np.testing.assert_allclose(upper, -result.fun, atol=TOL, rtol=0)
    weights = result.x[:-1].copy()
    assert weights.min() >= -1e-9
    if upper <= gains[single].min() + 1e-8:
        weights = np.eye(n)[single]
    else:
        weights = weights.clip(min=0)
        weights /= weights.sum()
    predicted = np.einsum("i,iwc->wc", weights, diffs)
    assert (predicted[:, 1:].ravel() <= budget + TOL).all()
    np.testing.assert_allclose((weights @ gains).min(), upper, atol=TOL, rtol=0)
    return weights, predicted, upper


def toy():
    base = np.array([[100., 20., 20., 1.], [200., 10., 10., 1.]])
    costs = np.broadcast_to(base, (3, 2, 4)).copy()
    np.testing.assert_array_equal(fit_mixture(costs)[0], [1., 0., 0.])
    costs[1:, :, 0] *= .9
    costs[1, :, 1:3] += [1, -1]
    costs[2, :, 1:3] += [-1, 1]
    weights, predicted, upper = fit_mixture(costs)
    np.testing.assert_allclose(weights, [0., .5, .5], atol=1e-10)
    np.testing.assert_allclose(predicted[:, 1:], 0., atol=1e-10)
    np.testing.assert_allclose(upper, 10.)
    costs[1:, :, 3] += .10
    np.testing.assert_allclose(fit_mixture(costs)[0], [.5, .25, .25], atol=1e-10)
    costs[1:] = base
    costs[1, :, 0] *= .9
    np.testing.assert_array_equal(fit_mixture(costs)[0], [0., 1., 0.])


def candidate_pool(folder, seed):
    directions = np.vstack([np.zeros(65), proposals(seed, np.zeros(65))["isotropic"]])
    sources = [(folder / "baseline", 0.)] + [(folder / "isotropic" / f"candidate{i}", 1.) for i in range(8)]
    costs = []
    identities = None
    for i, (root, size) in enumerate(sources):
        if i:
            with np.load(root / "proposal.npz") as saved:
                np.testing.assert_array_equal(saved["coefficient"], directions[i])
        measures = []
        for world in WORLDS:
            trajectories, values = fit_means(root, world, size)
            identifiers = list(zip(trajectories["day"], trajectories["member"]))
            if identities is None:
                identities = identifiers
            assert identifiers == identities
            measures.append(values)
        costs.append(measures)
    return directions, np.array(costs), sources


def extra_costs(study, original, center, basis, extra, vector, directions, sources):
    duplicate = next((i for i, same in enumerate(directions) if np.array_equal(same, vector)), -1)
    extra.mkdir(parents=True, exist_ok=True)
    identity = extra / "proposal.npz"
    if identity.exists():
        with np.load(identity) as stored:
            np.testing.assert_array_equal(vector, stored["coefficient"])
    else:
        assert not (extra / "fit").exists()
        publish(identity, coefficient=vector, duplicate=duplicate)
    size = 1.
    if duplicate >= 0:
        path, size = sources[duplicate]
        for world in WORLDS:
            study.out = path
            archive = study.run_path("fit", [size, 0., 0.], world)
            study.out = extra
            dest = study.run_path("fit", [size, 0., 0.], world)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                dest.hardlink_to(archive)
    study.out = extra
    set_direction(study, original, vector, basis, center)
    return measure(study, "fit", size), duplicate


def train(study, original, seed, basis, center, pool_folder, prior, folder):
    directions, costs, sources = candidate_pool(pool_folder, seed)
    weights, predicted, upper = fit_mixture(costs)
    vector = weights @ directions
    mirror = weights.copy()
    mirror[1:] = weights[1:].reshape(4, 2)[:, ::-1].ravel()
    np.testing.assert_allclose(mirror @ directions, -vector, rtol=0, atol=1e-15)
    assert np.linalg.norm(vector) <= .05 + 1e-12
    publish(folder / "fit.npz", directions=directions, costs=costs, weights=weights, mirror_weights=mirror,
            upper=upper, predicted=predicted, vector=vector)
    proposals_to_test = [(name, q, np.einsum("i,iwc->wc", mix, costs-costs[0]))
                         for name, q, mix in zip(ARMS, (vector, -vector), (weights, mirror))]
    test_extra_policies(study, original, seed, basis, center, pool_folder, prior, folder,
                        directions, costs, sources, proposals_to_test, "mixture")


def test_extra_policies(study, original, seed, basis, center, pool_folder, prior, folder,
                        directions, costs, sources, proposals_to_test, estimate_name):
    choices, checks, extra_rows = [], [], []
    reusable = [pool_folder / "isotropic"]
    for method, new, predicted in proposals_to_test:
        root = folder / method
        actual, duplicate = extra_costs(study, original, center, basis, root / "extra", new, directions, sources)
        all_costs = np.concatenate((costs[1:], actual[None]), axis=0)
        winner, feasible, _ = choose(costs[0], all_costs)
        coefficient = np.vstack([directions[1:], new])[winner] if winner >= 0 else directions[0]
        for world, expected, observed in zip(WORLDS, predicted, actual - costs[0]):
            record = dict(seed=seed, method=method, world=world, duplicate=duplicate, eligible=feasible[-1],
                          selected=winner == 8, radius=np.linalg.norm(new))
            for key, forecast, measured in zip(("air", "nh", "do", "mean_nh4"), expected, observed):
                record[estimate_name + "_" + key] = forecast
                record["actual_" + key] = measured
            extra_rows.append(record)
        shared_originals(seed, root, [prior / "joint"])
        reuse_rollouts(root, reusable, coefficient)
        publish(root / "direction.npz", coefficient=coefficient, winner=winner)
        study.out = root
        set_direction(study, original, coefficient, basis, center)
        scale, checked = check_direction(study, seed, method, winner >= 0)
        checks.extend(checked)
        choices.append(dict(seed=seed, method=method, candidate=winner, scale=scale))
        reusable.append(root)
    save_complete(pd.DataFrame(extra_rows), folder / "extra.csv")
    columns = ["seed", "method", "scale", "world", "air", "nh", "do", "mean_nh4_change", "accepted"]
    save_complete(pd.DataFrame(checks, columns=columns), folder / "backtracking.csv")
    save_complete(pd.DataFrame(choices), folder / "selection.csv")


def run(source, pool, prior, out, seed, train_method=train, arms=ARMS):
    folder = out / f"s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (folder / "metrics.csv").exists():
            return
        study = HistoricalStudy(seed, out, record_fit_nh4=True, record_check_nh4=True, record_nh4=True)
        original = study.head
        with np.load(source / f"s{seed}/basis.npz") as features:
            basis, center = features["basis"], features["center"]
        existing = pool / f"s{seed}"
        if not (folder / "selection.csv").exists():
            train_method(study, original, seed, basis, center, existing, prior / f"s{seed}", folder)
        reusable = [existing / "isotropic"]
        for arm in arms:
            path = folder / arm
            with np.load(path / "direction.npz") as fitted:
                reuse_rollouts(path, reusable, fitted["coefficient"])
            reusable.append(path)
        evaluate(study, folder, seed, basis, center, original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "pool", "prior", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("seed", type=int, choices=range(10,15))
    parser.add_argument("--toy-only", action="store_true")
    args = parser.parse_args()
    toy()
    if not args.toy_only:
        run(args.source, args.pool, args.prior, args.out, args.seed)
