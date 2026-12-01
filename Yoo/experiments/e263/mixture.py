"""Fit and evaluate day-long mixtures of frozen FCSRL policies with a shared guard."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

SEEDS = np.arange(10, 15)
MODELS = ("raw", "refit")
TOL = 1e-7


def episodes(root, period):
    """Return dates and the day × policy × model × outcome array."""
    series = []
    calendar = None
    for seed in SEEDS:
        models = []
        for world in MODELS:
            path = (root / "e201" / world / f"p108_s{seed}/shield_actor_1000.npz"
                    if period == "early" else root / "e260_cross/c108_p108" / world / f"s{seed}_1000.npz")
            with np.load(path) as f:
                dates = np.unique(f["day"])
                grid = pd.MultiIndex.from_product([dates, range(5)], names=["day", "member"])
                assert len(dates) == 40 and f["air"].shape == (200, 95)
                observed = pd.MultiIndex.from_arrays([f["day"], f["member"]], names=grid.names)
                assert observed.is_unique and observed.sort_values().equals(grid)
                end = np.column_stack([.25 * f["air"].sum(1), 15 * (f["nh4"] > 4).sum(1),
                                       15 * (f["max_do"] > 2).sum(1)])
            if calendar is None:
                calendar = dates
            np.testing.assert_array_equal(calendar, dates)
            models.append(end[observed.get_indexer(grid)].reshape(40, 5, 3).mean(1))
        series.append(np.stack(models, axis=1))
    return calendar, np.stack(series, axis=1)


def fit(training, reference):
    avg = training.mean(0)
    baseline = avg[reference]
    diffs = avg - baseline
    gains = -100 * diffs[:, :, 0] / baseline[:, 0]
    feasible = diffs[:, :, 1:].max(axis=(1, 2)) <= TOL
    single = np.argmax(np.where(feasible, gains.min(1), -np.inf))
    count = len(avg)
    quality = diffs[:, :, 1:].reshape(count, -1).T
    constraints = np.vstack([np.column_stack([-gains.T, np.ones(len(MODELS))]),
                             np.column_stack([quality, np.zeros(len(quality))])])
    optimum = linprog(np.r_[np.zeros(count), -1.], A_ub=constraints, b_ub=np.zeros(len(constraints)),
                      A_eq=[np.r_[np.ones(count), 0.]], b_eq=[1.],
                      bounds=[(0., 1.)] * count + [(None, None)], method="highs")
    if not optimum.success:
        raise RuntimeError(optimum.message)
    pure = np.eye(count)[single]
    weights = pure if -optimum.fun <= gains[single].min() + 1e-8 else optimum.x[:-1]
    assert np.isfinite(weights).all() and weights.min() >= -1e-12
    np.testing.assert_allclose(weights.sum(), 1., rtol=0, atol=1e-12)
    assert (quality @ weights).max() <= TOL
    np.testing.assert_allclose((weights @ gains).min(), -optimum.fun, atol=TOL, rtol=0)
    return {"mixture": weights, "single": pure, "uniform": np.full(count, 1. / count)}


def choose(weights, uniforms):
    """Draw a policy index once per date, shared across model predictions."""
    cdf = np.cumsum(weights)
    cdf[-1] = 1.
    return np.searchsorted(cdf, uniforms, side="right")


def fit_all(root, out):
    dates, early = episodes(root, "early")
    records = []
    for i, seed in enumerate(SEEDS):
        for method, w in fit(early[:20], i).items():
            records.extend(dict(reference_seed=seed, method=method, actor_seed=s, probability=p,
                                train_start=dates[0], train_end=dates[19]) for s, p in zip(SEEDS, w))
    out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(records).to_csv(out / "weights.csv", index=False)


def evaluate(root, out):
    policies = pd.read_csv(out / "weights.csv", float_precision="round_trip")
    records = []
    verdicts = []
    for number, period in enumerate(("early", "late")):
        dates, all_days = episodes(root, period)
        assert policies.train_end.max() < dates[20]
        days = all_days[20:]
        draws = np.random.default_rng(26300 + number).random((4096, len(days)))
        for i, seed in enumerate(SEEDS):
            group = policies[policies.reference_seed == seed]
            base = days[:, i].mean(0)
            change = days - days[:, i:i + 1]
            results = {}
            for method, rows in group.groupby("method"):
                rows = rows.sort_values("actor_seed")
                np.testing.assert_array_equal(rows.actor_seed, SEEDS)
                weights = rows.probability.to_numpy()
                delta = np.einsum("i,dimf->mf", weights, change) / len(days)
                realized = change[np.arange(len(days)), choose(weights, draws)].mean(1)
                gain = -100 * delta[:, 0] / base[:, 0]
                hits = (-100 * realized[:, :, 0] / base[:, 0] >= .5) & (realized[:, :, 1:].max(2) <= TOL)
                rate = hits.all(1).mean()
                results[method] = (delta, gain, rate)
                for j, model in enumerate(MODELS):
                    records.append(dict(period=period, model=model, reference_seed=seed, method=method,
                                        saving_pct=gain[j], air=delta[j, 0], nh=delta[j, 1], do=delta[j, 2],
                                        joint_schedule_rate=rate))
            mixed, gain, rate = results["mixture"]
            excess = mixed - results["single"][0]
            practical = gain.min() >= .5 and mixed[:, 1:].max() <= TOL and rate >= .8
            advantage = excess[:, 0].max() <= -1 and excess[:, 1:].max() <= TOL
            verdicts.append(dict(period=period, reference_seed=seed, practical=practical, versus_single=advantage,
                                 joint=practical and advantage))
    pd.DataFrame(records).to_csv(out / "metrics.csv", index=False)
    v = pd.DataFrame(verdicts)
    v.to_csv(out / "verdict.csv", index=False)
    print(v.groupby("reference_seed")[["practical", "versus_single", "joint"]].all())


def toy():
    # Two air-saving policies trade opposite quality costs; only their balanced mix is feasible.
    actions = np.array([[100, 10, 10], [95, 12, 8], [95, 8, 12]])
    sample = np.broadcast_to(actions[None, :, None], (3, 3, 2, 3))
    result = fit(sample, 0)
    np.testing.assert_allclose(result["mixture"], [0, .5, .5])
    np.testing.assert_array_equal(result["single"], [1, 0, 0])
    np.testing.assert_array_equal(choose(result["mixture"], np.array([0., .499, .5, .999])), [1, 1, 2, 2])
    np.testing.assert_array_equal(fit(sample[:, :1], 0)["mixture"], [1.])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("toy", "fit", "evaluate"))
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    if a.task == "toy":
        toy()
    elif a.task == "fit":
        fit_all(a.root, a.out)
    else:
        evaluate(a.root, a.out)
