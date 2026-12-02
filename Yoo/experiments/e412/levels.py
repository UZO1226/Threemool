"""Bound a single common three-leaf rule on thresholds available in training."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e408"))
import policy


def observations(case, method):
    keep = np.flatnonzero(case.code)
    if method == "change":
        return case.x["response"][keep]
    end = 6 * ((case.code[keep] - 1) // 3) + 13
    levels = case.paths[0, keep, end, 1:].astype(np.float32).astype(float)
    for path in case.paths[1:]:
        np.testing.assert_array_equal(path[keep, end, 1:].astype(np.float32), levels)
    return np.column_stack((levels, case.x["response"][keep, 2]))


def assemble(cases, method):
    features, costs = [], []
    for i, case in enumerate(cases):
        x = observations(case, method)
        active = case.code > 0
        delta = policy.capacity.contributions(case.paths, case.neutral)
        assert not delta[~active].any()
        block = np.zeros((len(x), 3, 2 * len(cases), 4))
        block[:, :, 2*i:2*i+2] = delta[active]
        features.append(x)
        costs.append(block)
    return np.concatenate(features), np.concatenate(costs)


def optimize(train, x, costs):
    best, chosen = -np.inf, None
    for root, child, side, train_leaves in policy.tree.partitions(train):
        leaf_rule = policy.tree.Tree(tuple(range(len(train_leaves))), root, child, side)
        labels = leaf_rule.predict(x)
        choices = policy.tree.ACTIONS[len(train_leaves)-1]
        totals = sum(costs[labels == i].sum(0)[choices[:, i]] for i in range(len(train_leaves)))
        safe = (totals[..., 1:] <= policy.tree.LIMIT + 1e-10).all(axis=(1, 2))
        scores = np.where(safe, -totals[..., 0].max(1), -np.inf)
        index = int(scores.argmax())
        if scores[index] > best + 1e-10:
            best = float(scores[index])
            chosen = policy.tree.Tree(tuple(map(int, choices[index])), root, child, side)
    return best, chosen


def verify(cases, method, rule, bound):
    rows = []
    for (stage, world), case in cases.items():
        selected = np.zeros(len(case.code), int)
        selected[case.code > 0] = rule.predict(observations(case, method))
        trace = case.paths[selected, np.arange(len(selected))]
        for end in policy.capacity.ENDS:
            ref = policy.capacity.report.physical(case.neutral, end).mean(0)
            delta = policy.capacity.report.physical(trace, end).mean(0) - ref
            assert (delta[1:] <= policy.tree.LIMIT + 1e-8).all()
            rows.append(dict(stage=stage, world=world, end=end, saving=-100*delta[0]/ref[0],
                             **dict(zip(policy.capacity.report.MEASURES, delta))))
    np.testing.assert_allclose(min(row["saving"] for row in rows), bound, rtol=0, atol=1e-8)
    return rows


def run(root, seeds):
    reference = pd.read_csv(policy.HERE / "rules.csv").query('stage=="check" and method=="response"').set_index("seed")
    all_bounds, metrics = [], []
    for seed in seeds:
        past = {(period, world): policy.load(root, seed, period, world, "off")
                for period in ("fit", "check") for world in policy.model.pi.WORLDS}
        training = {key: case for key, case in past.items() if key[0] == "fit"}
        for method in ("change", "level"):
            train, _ = assemble(training.values(), method)
            for scope, cases in (("fit", training), ("common", past)):
                x, costs = assemble(cases.values(), method)
                bound, rule = optimize(train, x, costs)
                if scope == "fit" and method == "change":
                    old = reference.loc[seed, "optimum"]
                    assert pd.isna(old) == (rule is None)
                    if rule is not None:
                        np.testing.assert_allclose(bound, old, rtol=0, atol=1e-8)
                if scope == "fit":
                    train_best = bound
                else:
                    assert bound <= train_best + 1e-8
                tag = dict(seed=seed, method=method, scope=scope)
                if rule is not None:
                    metrics.extend(dict(**tag, **row) for row in verify(cases, method, rule, bound))
                all_bounds.append(dict(**tag, safe=rule is not None, half=bound >= .5,
                                       minimum=bound if rule is not None else None,
                                       rule=json.dumps(asdict(rule)) if rule is not None else None))
    return pd.DataFrame(all_bounds), pd.DataFrame(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    bounds, metrics = run(args.root, [10] if args.smoke else range(10, 15))
    print(bounds.groupby(["method", "scope"])[["safe", "half"]].sum().to_string())
    if not args.smoke:
        bounds.to_csv(HERE / "bounds.csv", index=False)
        metrics.to_csv(HERE / "metrics.csv", index=False)
