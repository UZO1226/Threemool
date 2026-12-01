"""Learn constrained daily cut probabilities and evaluate complete sampled schedules."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e256"))
from morning import FEATURES, morning
from portfolio import WORLDS

FIELDS = ["air", "nh", "do"]
TOL = 1e-7
METHODS = ("constant", "deterministic", "conditional")


def endpoints(frame, days):
    grid = pd.MultiIndex.from_product([days, (1000, 900), WORLDS], names=["day", "scale", "model"])
    values = frame.set_index(grid.names, verify_integrity=True).loc[grid, FIELDS].to_numpy().reshape(len(days), 2, 2, 3)
    return values[:, 0], values[:, 1] - values[:, 0]


def expected(base, delta, probabilities):
    change = (delta * probabilities[:, None, None]).mean(axis=0)
    savings = -100 * change[:, 0] / base[:, :, 0].mean(axis=0)
    return savings, change


def optimize(base, delta, leaf):
    membership = np.eye(leaf.max() + 1)[leaf]
    # a leaf probability controls that subset's contribution to the period mean
    coef = np.einsum("dl,dmf->mfl", membership, delta) / len(leaf)
    coef[:, 0] *= 100 / base[:, :, 0].mean(axis=0)[:, None]
    limits = np.column_stack([coef.reshape(6, -1), [1, 0, 0, 1, 0, 0]])
    obj = np.r_[np.zeros(membership.shape[1]), -1]
    result = linprog(obj, A_ub=limits, b_ub=np.zeros(6),
                     bounds=[(0, 1)] * membership.shape[1] + [(None, None)], method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    rates = np.clip(result.x[:-1], 0, 1)
    savings, change = expected(base, delta, rates[leaf])
    assert change[:, 1:].max() <= TOL
    np.testing.assert_allclose(savings.min(), -result.fun, atol=TOL)
    return rates


def fit(sensors, base, delta, method):
    n = len(sensors)
    splits = [("constant", 0., np.zeros(n, dtype=int))]
    if method != "constant":
        for name in FEATURES:
            for threshold in sensors[name].quantile([.25, .5, .75]):
                leaf = (sensors[name] > threshold).to_numpy(int)
                if min(leaf.sum(), n - leaf.sum()) >= 5:
                    splits.append((name, threshold, leaf))
    best = -np.inf
    for name, threshold, leaf in splits:
        leaves = leaf.max() + 1
        if method == "deterministic":
            options = [np.array(p) for p in product((0., 1.), repeat=leaves)]
        else:
            options = [optimize(base, delta, leaf)]
        for rates in options:
            gain, change = expected(base, delta, rates[leaf])
            if change[:, 1:].max() <= TOL and gain.min() > best + 1e-8:
                best = gain.min()
                rule = dict(feature=name, threshold=threshold, left=rates[0], right=rates[-1], train_gain=best)
    return rule


def design(root, out):
    data = pd.read_csv(root / "e255_portfolio/daily.csv").query("prefix==108")
    sensors = morning(root, 108).iloc[:20]
    rows = []
    for seed, frame in data.groupby("seed"):
        base, delta = endpoints(frame[frame.scale.isin((900, 1000))], sensors.index)
        for method in METHODS:
            rows.append(dict(seed=seed, method=method, **fit(sensors, base, delta, method)))
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "rules.csv", index=False)


def late(root, seed, plant, days):
    rows = []
    for scale, model in product((900, 1000), WORLDS):
        path = root / "e260_cross" / f"c108_p{plant}" / model / f"s{seed}_{scale}.npz"
        with np.load(path) as f:
            frame = pd.DataFrame(dict(day=f["day"], member=f["member"], air=.25 * f["air"].sum(1),
                                      nh=15 * (f["nh4"] > 4).sum(1), do=15 * (f["max_do"] > 2).sum(1)))
        assert not frame.duplicated(["day", "member"]).any() and frame.groupby("day").member.nunique().eq(5).all()
        rows.append(frame.groupby("day")[FIELDS].mean().reset_index().assign(scale=scale, model=model))
    return endpoints(pd.concat(rows), days)


def evaluate(root, out):
    rules = pd.read_csv(out / "rules.csv", float_precision="round_trip")
    early = pd.read_csv(root / "e255_portfolio/daily.csv").query("prefix==108 and scale in (900,1000)")
    rows = []
    for period, plant in (("early", 108), ("late", 108), ("late", 148)):
        sensors = morning(root, 108 if period == "early" else 148).iloc[20:]
        draws = np.random.default_rng(26100 + int(period == "late")).random((4096, len(sensors)))
        for seed, group in rules.groupby("seed"):
            if period == "early":
                base, delta = endpoints(early.query("seed==@seed"), sensors.index)
            else:
                base, delta = late(root, seed, plant, sensors.index)
            for rule in group.itertuples():
                prob = np.full(len(sensors), rule.left) if rule.feature == "constant" else np.where(
                    sensors[rule.feature] <= rule.threshold, rule.left, rule.right)
                gain, change = expected(base, delta, prob)
                schedule = draws < prob
                realized = np.einsum("rd,dmf->rmf", schedule, delta) / len(sensors)
                relative = -100 * realized[:, :, 0] / base[:, :, 0].mean(0)
                hit = (relative >= .5) & (realized[:, :, 1:].max(axis=2) <= TOL)
                for j, model in enumerate(WORLDS):
                    rows.append(dict(period=period, plant=plant, seed=seed, method=rule.method, model=model,
                                     saving_pct=gain[j], air=change[j, 0], nh=change[j, 1], do=change[j, 2],
                                     expected_cut_days=prob.sum(), realized_joint=hit.all(axis=1).mean()))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "metrics.csv", index=False)
    by = ["period", "plant", "seed"]
    score = metrics.groupby(by + ["method"]).saving_pct.min().unstack()
    actual = metrics.query("method=='conditional'").groupby(by)
    score["joint_schedule_rate"] = actual.realized_joint.first()
    score["quality"] = actual[["nh", "do"]].max().max(axis=1) <= TOL
    score["passed"] = (score.conditional >= .5) & (score.conditional >= score.constant + .5) & (
        score.conditional >= score.deterministic + .5) & score.quality & (score.joint_schedule_rate >= .8)
    score.to_csv(out / "verdict.csv")
    print(score.reset_index().query("plant==108").groupby("seed").passed.all())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("fit", "evaluate"))
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    (design if a.mode == "fit" else evaluate)(a.root, a.out)
