"""Independently reconstruct direct-search rankings, selected weights, and development outcomes."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e272.report import read_scores, verify
from e276.report import concentrations, read_run
from e277.report import check_concentration
from search import METHODS, WORLDS, proposals, save_complete


def fit_means(folder, world, size):
    run = read_run(folder, "fit", world, size)
    dates, members = np.unique(run["day"]), np.unique(run["member"])
    assert (len(dates), len(members)) == (12, 5)
    assert len(set(zip(run["day"], run["member"]))) == 60
    np.testing.assert_array_equal(15 * (run["nh4"] > 4).sum(axis=1), run["outcomes"][:, 1])
    return run, np.r_[run["outcomes"].mean(axis=0), run["nh4"].mean()]


def verify_ranking(folder, prior, seed, rule):
    with np.load(prior / "fit.npz") as reference:
        expected = proposals(seed, reference["joint"])[rule.method]
    root = folder / rule.method
    with np.load(root / "direction.npz") as direction:
        np.testing.assert_array_equal(expected, direction["proposals"])
        winner = int(direction["winner"])
        coef = direction["coefficient"]
    data = pd.read_csv(folder / "candidates.csv").query("method == @rule.method")
    assert len(data) == 16 and not data.duplicated(["candidate", "world"]).any()
    ranked = []
    for index in range(8):
        pair = []
        eligible = True
        candidate = root / f"candidate{index}"
        with np.load(candidate / "proposal.npz") as proposal:
            np.testing.assert_array_equal(proposal["coefficient"], expected[index])
        for world in WORLDS:
            base, before = fit_means(folder / "baseline", world, 0.)
            modified, after = fit_means(candidate, world, 1.)
            for key in ("day", "member"):
                np.testing.assert_array_equal(modified[key], base[key])
            diff = after - before
            gain = -100 * diff[0] / before[0]
            row = data.query("candidate == @index and world == @world").iloc[0]
            np.testing.assert_allclose([gain, *diff], row[["saving_pct","air","nh","do","mean_nh4_change"]].astype(float))
            pair.append(gain)
            eligible &= gain > 0 and max(diff[1:3]) <= 1e-7 and diff[3] <= .05
        assert (data.loc[data.candidate == index, "eligible"] == eligible).all()
        if eligible:
            ranked.append((min(pair), -index))
    idx = -max(ranked)[1] if ranked else -1
    assert idx == winner == rule.candidate
    np.testing.assert_array_equal(coef, np.zeros(65) if idx < 0 else expected[idx])
    with np.load(root / "head.npz") as head:
        np.testing.assert_array_equal(head["coordinates"], rule.scale * coef)


def verify_backtracking(folder, seed, rules):
    """Check every archived trial, including reductions rejected before fallback."""
    attempts = pd.read_csv(folder / "backtracking.csv")
    assert set(attempts.method) <= set(rules.method) and (attempts.seed == seed).all()
    assert not attempts.duplicated(["method", "world", "scale"]).any()
    columns = ["air", "nh", "do", "mean_nh4_change"]
    for rule in rules.itertuples(index=False):
        root = folder / rule.method
        expected = []
        accepted_scale = 0.
        for size in ((1., .5, .25) if rule.candidate >= 0 else ()):
            pair = []
            for world in WORLDS:
                base = read_scores(root, "check", world, [0., 0., 0.])
                changed = read_scores(root, "check", world, [size, 0., 0.])
                assert base.index.equals(changed.index) and len(base) == 12
                diff = (changed - base).mean()
                level = check_concentration(root, world, size)
                pair.append([diff.air, diff.nh, diff["do"], level])
            delta = np.asarray(pair)
            ok = bool((delta[:, 0] < 0).all() and (delta[:, 1:3] <= 1e-7).all()
                      and (delta[:, 3] <= .05).all())
            for world, values in zip(WORLDS, pair):
                expected.append((size, world))
                trial = attempts[(attempts.method == rule.method) & (attempts.scale == size)
                                 & (attempts.world == world)]
                assert len(trial) == 1 and trial.accepted.item() == ok
                np.testing.assert_allclose(trial[columns].to_numpy().ravel(), values, rtol=0, atol=1e-8)
            if ok:
                accepted_scale = size
                break
        recorded = attempts.loc[attempts.method == rule.method, ["scale", "world"]]
        assert list(recorded.itertuples(index=False, name=None)) == expected
        assert rule.scale == accepted_scale


def audit_outcomes(results_root, seed, folder, rules, scores):
    roots = {method: folder / method for method in rules.method}
    results, days = [], []
    verify_backtracking(folder, seed, rules)
    verify(rules, scores, roots, check_extra=lambda rule, root, world, size: check_concentration(root,world,size) <= .05)
    rules = rules.set_index("method")
    for row in scores.itertuples(index=False):
        root, scale = roots[row.method], rules.loc[row.method,"scale"]
        conc = pd.DataFrame(concentrations(results_root, seed, root, row.period, row.world, scale)).set_index("day")
        base = read_scores(root, row.period, row.world, [0., 0., 0.])
        after = read_scores(root, row.period, row.world, [scale, 0., 0.])
        assert base.index.equals(conc.index) and after.index.equals(base.index)
        daily = conc.join((after - base).add_prefix("delta_")).assign(base_air=base.air)
        days.append(daily.assign(seed=seed, method=row.method, period=row.period, world=row.world).reset_index())
        results.append(dict(**row._asdict(), mean_nh4_change=conc.change.mean(),
                            strong_pass=row.passed and conc.change.mean() <= .05))
    return results, days


def report(prior, out, seeds, aggregate):
    results, days = [], []
    for seed in seeds:
        folder = out / f"s{seed}"
        rules = pd.read_csv(folder / "selection.csv")
        scores = pd.read_csv(folder / "metrics.csv")
        assert set(rules.method) == set(METHODS) and len(rules) == 2
        assert len(scores) == 8 and not scores.duplicated(["method","period","world"]).any()
        for rule in rules.itertuples():
            verify_ranking(folder, prior / f"s{seed}", seed, rule)
        records, paired_days = audit_outcomes(out.parent, seed, folder, rules, scores)
        results.extend(records)
        days.extend(paired_days)
    scores = pd.DataFrame(results)
    verdict = scores.groupby(["seed", "method"])[["passed","strong_pass"]].all().reset_index()
    comparison = verdict.pivot(index="seed", columns="method", values="strong_pass")
    comparison["guided_only"] = comparison.guided & ~comparison.isotropic
    comparison["isotropic_only"] = comparison.isotropic & ~comparison.guided
    previous = pd.read_csv(prior / "verdict.csv").query("method == 'joint'").set_index("seed")
    comparison["prior_joint"] = previous.loc[comparison.index,"strong_pass"]
    keys = ["seed", "period", "world"]
    measures = ["saving_pct", "nh", "do", "mean_nh4_change"]
    prior_rows = pd.read_csv(prior / "metrics.csv").query("method == 'joint'")
    paired = scores.merge(prior_rows[keys + measures], on=keys, validate="many_to_one", suffixes=("", "_prior"))
    assert len(paired) == len(scores)
    for measure in measures:
        paired[measure + "_minus_prior"] = paired[measure] - paired[measure + "_prior"]
    daily = pd.concat(days, ignore_index=True)
    assert len(daily) == len(seeds)*2*4*20
    if aggregate:
        for name, table in (("daily",daily), ("metrics",scores), ("against_prior",paired), ("verdict", verdict), ("comparison",comparison.reset_index())):
            save_complete(table, out / f"{name}.csv")
        for name in ("selection", "candidates", "backtracking"):
            tables = [pd.read_csv(out / f"s{seed}/{name}.csv") for seed in seeds]
            save_complete(pd.concat(tables, ignore_index=True), out / f"{name}.csv")
    print(comparison)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10,15))
    args = parser.parse_args()
    report(args.prior, args.out, [args.seed] if args.seed else list(range(10,15)), args.seed is None)
