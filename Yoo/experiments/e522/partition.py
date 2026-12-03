"""Estimate suffix contrasts in sensor groups built on separate historical dates."""
import argparse
from functools import partial
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from e520 import suffix
from e520.verify_results import six_conditions, verify

PROJECT = "e522_partitioned_suffix_costs"
METHODS = ("baseline", "joint", "root", "adaptive", "honest")


def observations(x):
    # The observed changes telescope from the 30-minute water measurements.
    current = x[..., 3:5] + x[..., 8:10] + x[..., -2:]
    return np.concatenate((current, x[..., -3:]), axis=-1)


def day_weights(days):
    _, inverse, counts = np.unique(days, return_inverse=True, return_counts=True)
    return 1. / counts[inverse]


def daily_mean(cost, days):
    return np.average(cost, axis=0, weights=day_weights(days))


class Groups:
    def __init__(self, x, cost, volume, days):
        unique = np.unique(days)
        self.overall = daily_mean(cost, days)
        self.groups = []
        # Keep overlapping 30-hour calendar windows on the same side.
        ordinal = unique.astype(int)
        blocks = np.split(unique, np.flatnonzero(np.diff(ordinal) > 1) + 1)
        if len(blocks) < 2:
            return
        folds = [[], []]
        for block in blocks:
            side = int(len(folds[0]) > len(folds[1]))
            folds[side].extend(block)
        halves = np.isin(days, folds[0])
        distance = np.abs(np.subtract.outer(np.asarray(folds[0]).astype(int), np.asarray(folds[1]).astype(int)))
        assert distance.min() > 1
        for train in (halves, ~halves):
            tree = None
            if len(np.unique(days[train])) >= 4:
                target = cost[train] - cost[train].mean(axis=1, keepdims=True)
                target[..., 0] *= 100 / volume[train, None, :]
                target /= suffix.fb.prior.effect.stable.UNIT
                tree = DecisionTreeRegressor(max_depth=2, min_weight_fraction_leaf=.2, random_state=0)
                tree.fit(x[train], target.reshape(train.sum(), -1), sample_weight=day_weights(days[train]))
            leaves = tree.apply(x) if tree is not None else np.zeros(len(days), dtype=int)
            estimates = {}
            for method, rows in (("honest", ~train), ("adaptive", train)):
                avg = daily_mean(cost[rows], days[rows])
                values = {}
                for node in np.unique(leaves[rows]):
                    subset = rows & (leaves == node)
                    if len(np.unique(days[subset])) >= 2:
                        values[node] = daily_mean(cost[subset], days[subset])
                estimates[method] = (len(np.unique(days[rows])), avg, values)
            self.groups.append((tree, estimates))

    def predict(self, method, x):
        if method == "root" or not self.groups:
            return self.overall
        sums = np.zeros_like(self.overall)
        weight = 0
        for tree, estimates in self.groups:
            leaf = tree.apply(x[None]).item() if tree is not None else 0
            n, fallback, means = estimates[method]
            sums += n * means.get(leaf, fallback)
            weight += n
        return sums / weight


class Study(suffix.Study):
    project = PROJECT
    methods = METHODS

    def __init__(self, root, seed, pilot):
        super().__init__(root, seed, pilot)
        self.partitions = {}

    def partition_costs(self, method, stage, date, world, prefix, x, calendar, slots):
        key = stage, date, world, prefix
        if key not in self.partitions:
            bank = self.later[world, prefix]
            held = np.asarray(self.study.dates[stage], dtype="datetime64[D]")
            keep = (bank.days + 1 < date) & ~np.isin(bank.days, np.r_[held-1, held, held+1])
            assert keep.any()
            self.partitions[key] = Groups(observations(bank.x["water"][keep]), bank.delta[keep][:, slots],
                                          bank.volume[keep], bank.days[keep])
        return self.partitions[key].predict(method, observations(x))

    def decide(self, method, date, stage, parent, prefix, x):
        if method in ("baseline", "joint"):
            return super().decide(method, date, stage, parent, prefix, x)
        return super().decide("joint", date, stage, parent, prefix, x,
                              predictor=partial(self.partition_costs, method))

    def live(self, case, stage, world, plan, method):
        picks, trace = super().live(case, stage, world, plan, method)
        if method in ("baseline", "joint"):
            filename = f"{stage}_{world}_{method}.npz"
            with np.load(self.root / suffix.PROJECT / self.study.out.name / filename) as old:
                np.testing.assert_array_equal(old["mask"], picks)
                np.testing.assert_array_equal(old["trace"], trace)
        return picks, trace


def self_check():
    days = np.repeat(2 * np.arange(9), 2)
    x = np.column_stack((days, np.arange(len(days)) % 2))
    cost = np.zeros((len(days), 2, 2, 4))
    cost[:, 1, :, 2] = (days[:, None] > 8) * 30.
    volume = np.full((len(days), 2), 100.)
    original = Groups(x, cost, volume, days)
    changed = cost.copy()
    changed[(days // 2) % 2 == 1, 1] += 600
    other = Groups(x, changed, volume, days)
    for model in (original, other):
        assert len(model.groups) == 2
    tree, estimates = original.groups[0]
    tree2, _ = other.groups[0]
    assert not Groups(x, cost, volume, days // 2).groups
    np.testing.assert_array_equal(tree.apply(x), tree2.apply(x))
    leaf = tree.apply(x[:1]).item()
    rows = ((days // 2) % 2 == 1) & (tree.apply(x) == leaf)
    n, avg, means = estimates["honest"]
    assert n == 4 and len(np.unique(days[rows])) >= 2
    np.testing.assert_allclose(means.get(leaf, avg), daily_mean(cost[rows], days[rows]))
    # Unequal member counts still give each historical date one vote.
    np.testing.assert_allclose(daily_mean(np.array([0., 0., 6.]), np.array([1, 1, 2])), 3.)


def collect(root):
    dest = root / PROJECT
    def table(name):
        return pd.concat([pd.read_csv(dest / f"s{s}" / f"{name}.csv").assign(seed=s) for s in range(10, 15)])
    metrics, decisions, pairs = (table(name) for name in ("metrics", "decisions", "pairs"))
    metrics.to_csv(HERE / "metrics.csv", index=False)
    decisions.to_csv(HERE / "decisions.csv", index=False)
    verify(root, HERE, PROJECT, METHODS, [("baseline", m) for m in METHODS[1:]])
    metrics.groupby(["seed", "method", "stage"]).half.all().unstack().to_csv(HERE / "by_seed.csv")
    six_conditions(metrics).to_csv(HERE / "six_conditions.csv", index=False)
    keys = ["seed", "stage", "world", "day", "member", "mask", "end"]
    fields = ["anchor", *suffix.METRICS]
    base = pairs.query("method=='baseline'").set_index(keys).sort_index()
    for method, values in pairs.groupby("method"):
        current = values.set_index(keys).sort_index()
        pd.testing.assert_frame_equal(base[fields], current[fields])
        if method in ("baseline", "joint"):
            old = pd.concat([pd.read_csv(root / suffix.PROJECT / f"s{s}" / "pairs.csv").assign(seed=s)
                             for s in range(10, 15)])
            old = old[old.method == method].set_index(keys).sort_index()
            pd.testing.assert_frame_equal(current, old[current.columns])
    observed = ["at45", "second_flow", "nh_change", "do_change"]
    index = keys[:5]
    reference = decisions.query("method=='baseline'").set_index(index).sort_index()
    for method, values in decisions.groupby("method"):
        pd.testing.assert_frame_equal(reference[observed], values.set_index(index).sort_index()[observed])
    pairs["response"] = np.select([pairs["do"] < 0, pairs["do"] > 0], ["better", "worse"], default="same")
    pairs["predicted"] = pairs.pred_do < -1e-9
    pairs["used"] = pairs["mask"] == pairs["chosen"]
    pairs.groupby(["seed", "stage", "world", "end", "method", "response"]).agg(
        pairs=("mask", "size"), predicted=("predicted", "sum"), used=("used", "sum")).to_csv(HERE / "direction.csv")
    suffix.errors(pairs).to_csv(HERE / "pair_errors.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10, 15))
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    self_check()
    if args.seed is None:
        collect(args.root)
    else:
        study = Study(args.root, args.seed, args.pilot)
        study.run(args.pilot)
        if not args.pilot:
            pd.DataFrame(study.pairs).to_csv(study.study.out / "pairs.csv", index=False)
