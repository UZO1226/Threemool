"""Check the mixture bound, replayed candidate choices and paired development outcomes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from synthesis import ARMS, LEVEL_LIMIT, WORLDS, candidate_pool, save_complete
from report import audit_outcomes, fit_means
from e276.report import read_run


def certify_bound(delta, baseline, weights, stored):
    gains = -100 * delta[:, :, 0] / baseline[:, 0]
    water = delta[:, :, 1:].reshape(len(delta), 6)
    budgets = np.tile([0., 0., LEVEL_LIMIT], 2)
    # Independent minimax dual: one mixing coefficient for the two gains and six water prices.
    A = np.column_stack([gains[:, 0] - gains[:, 1], -water, -np.ones(len(delta))])
    c = np.r_[0., budgets, 1.]
    dual = linprog(c, A_ub=A, b_ub=-gains[:, 1],
                   bounds=[(0., 1.)] + [(0., None)] * 6 + [(None, None)], method="highs-ipm")
    assert dual.success and weights.min() >= 0
    assert np.all(weights @ water <= budgets + 1e-7)
    np.testing.assert_allclose(weights.sum(), 1., atol=1e-12, rtol=0)
    np.testing.assert_allclose([stored, (weights @ gains).min()], dual.fun, atol=1e-7, rtol=0)


def audit_fit(folder, pool, seed, rules):
    directions, costs, sources = candidate_pool(pool, seed)
    with np.load(folder / "fit.npz") as f:
        np.testing.assert_array_equal(costs, f["costs"])
        np.testing.assert_array_equal(directions, f["directions"])
        weights, mirror, vector = f["weights"], f["mirror_weights"], f["vector"]
        np.testing.assert_allclose(vector, weights @ directions, rtol=0, atol=1e-15)
        certify_bound(costs-costs[0], costs[0], weights, f["upper"].item())
        np.testing.assert_allclose(f["predicted"], np.einsum("i,iwc->wc", weights, costs-costs[0]), atol=1e-9)
    np.testing.assert_array_equal(mirror[1:].reshape(4, 2), weights[1:].reshape(4, 2)[:, ::-1])
    np.testing.assert_array_equal(mirror[0], weights[0])
    for name, probs, q in zip(ARMS, (weights, mirror), (vector, -vector)):
        expected = []
        for j, world in enumerate(WORLDS):
            per_episode = []
            for path, size in sources:
                run = read_run(path, "fit", world, size)
                per_episode.append(np.column_stack([run["outcomes"], run["nh4"].mean(axis=1)]))
            per_episode = np.asarray(per_episode)
            expected.append((np.einsum("i,iec->ec", probs, per_episode) - per_episode[0]).mean(axis=0))
        audit_extra(folder, name, q, expected, "mixture", directions, costs, sources[0][0], rules)


def audit_extra(folder, name, vector, expected, estimate_name, directions, costs, baseline_root, rules):
    root = folder / name
    extras = pd.read_csv(folder / "extra.csv").set_index(["method", "world"])
    assert len(extras) == 4 and extras.index.is_unique
    truth = []
    for j, world in enumerate(WORLDS):
        row = extras.loc[name,world]
        with np.load(root / "extra/proposal.npz") as extra:
            np.testing.assert_array_equal(vector, extra["coefficient"])
            duplicate = next((i for i, co in enumerate(directions) if np.array_equal(co, vector)), -1)
            assert int(extra["duplicate"]) == row.duplicate == duplicate
        changed, actual = fit_means(root / "extra", world, 0. if duplicate == 0 else 1.)
        baseline = read_run(baseline_root, "fit", world, 0.)
        for key in ("day", "member"):
            np.testing.assert_array_equal(changed[key], baseline[key])
        keys = ("air", "nh", "do", "mean_nh4")
        np.testing.assert_allclose(expected[j], [row[estimate_name + "_" + k] for k in keys], rtol=0, atol=1e-8)
        np.testing.assert_allclose(actual - costs[0,j], [row["actual_" + k] for k in keys], rtol=0, atol=1e-8)
        truth.append(actual)
    candidates = np.concatenate([costs[1:], np.asarray(truth)[None]])
    valid = []
    for i, candidate in enumerate(candidates):
        delta = candidate - costs[0]
        ok = np.all(delta[:,0] < 0) and delta[:,1:3].max() <= 1e-7 and delta[:,3].max() <= LEVEL_LIMIT
        if i == 8:
            assert (extras.loc[name].eligible == ok).all()
        if ok:
            valid.append((min(-100 * delta[:,0] / costs[0,:,0]), -i))
    winner = -max(valid)[1] if valid else -1
    rule = rules.set_index("method").loc[name]
    assert rule.candidate == winner and (extras.loc[name].selected == (winner == 8)).all()
    coeff = np.vstack([directions[1:], vector])[winner] if winner >= 0 else directions[0]
    with np.load(root / "direction.npz") as fitted, np.load(root / "head.npz") as deployed:
        np.testing.assert_array_equal(fitted["coefficient"], coeff)
        np.testing.assert_array_equal(deployed["coordinates"], rule.scale * coeff)


def report(pool, out, seeds, aggregate, arms=ARMS, fit_checker=audit_fit):
    metrics, days = [], []
    for seed in seeds:
        folder = out / f"s{seed}"
        rules = pd.read_csv(folder / "selection.csv")
        scores = pd.read_csv(folder / "metrics.csv")
        assert len(rules) == 2 and set(rules.method) == set(arms)
        assert len(scores) == 8 and not scores.duplicated(["method", "period", "world"]).any()
        fit_checker(folder, pool / f"s{seed}", seed, rules)
        matched, daily = audit_outcomes(out.parent, seed, rules, scores, {arm: folder / arm for arm in arms})
        metrics.extend(matched)
        days.extend(daily)
    metrics = pd.DataFrame(metrics)
    verdict = metrics.groupby(["seed", "method"])[["passed", "strong_pass"]].all().reset_index()
    print(verdict.to_string(index=False), flush=True)
    if aggregate:
        direct = pd.read_csv(pool / "verdict.csv").query("method == 'isotropic'").set_index("seed")
        table = verdict.pivot(index="seed", columns="method", values="strong_pass")
        table["direct"] = direct.loc[table.index, "strong_pass"]
        for other in (arms[1], "direct"):
            table[arms[0] + "_only_vs_" + other] = table[arms[0]] & ~table[other]
            table[other + "_only"] = table[other] & ~table[arms[0]]
        daily = pd.concat(days, ignore_index=True)
        assert len(daily) == len(seeds) * 2 * 4 * 20
        for name, df in (("metrics",metrics),("daily",daily),("verdict",verdict),("comparison",table.reset_index())):
            save_complete(df, out / f"{name}.csv")
        for name in ("selection", "extra", "backtracking"):
            rows = [pd.read_csv(out / f"s{seed}/{name}.csv") for seed in seeds]
            save_complete(pd.concat(rows, ignore_index=True), out / f"{name}.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10,15))
    args = parser.parse_args()
    report(args.pool, args.out, [args.seed] if args.seed else range(10,15), args.seed is None)
