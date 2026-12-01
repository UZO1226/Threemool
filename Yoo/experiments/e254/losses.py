"""Estimate the three signed cut effects using distinct historical days."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e253"))
from recover import FEATURES, IDS, MODELS, OUTCOMES, evaluate, load

TARGETS = ["delta_" + k for k in OUTCOMES]


def signed_effect(neighbors, bank):
    local = np.zeros_like(neighbors[:, 0, :])
    constant = np.zeros_like(local)
    for sign in (1, -1):
        positive = sign * neighbors > 0
        count = positive.sum(axis=1)
        size = (positive * neighbors * sign).sum(axis=1) / np.maximum(1, count)
        rate = count / neighbors.shape[1]
        group = bank * sign > 0
        global_size = (group * bank * sign).sum(axis=0) / np.maximum(1, group.sum(axis=0))
        local += sign * rate * size
        constant += sign * rate * global_size
    np.testing.assert_allclose(local, neighbors.mean(axis=1), atol=1e-10)
    return local, constant


def predict(train, test):
    scale = train[list(FEATURES)].std(ddof=0).to_numpy()
    assert np.all(scale > 0) and max(train.day) < min(test.day)
    query = test[list(FEATURES)].to_numpy() / scale
    worst = {}
    for model in MODELS:
        bank = train[train.model == model].reset_index(drop=True)
        dist = cdist(query, bank[list(FEATURES)].to_numpy() / scale, metric="sqeuclidean")
        nearest = []
        for _, group in bank.groupby("day", sort=True):
            ids = group.index.to_numpy()
            nearest.append(ids[dist[:, ids].argmin(axis=1)])
        by_day = np.column_stack(nearest)
        ranks = np.argsort(np.take_along_axis(dist, by_day, axis=1), axis=1, kind="stable")
        neighbors = np.take_along_axis(by_day, ranks[:, :8], axis=1)
        y = bank[TARGETS].to_numpy()
        for name, values in zip(("magnitude", "frequency"), signed_effect(y[neighbors], y)):
            worst[name] = values if name not in worst else np.maximum(worst[name], values)
    return worst


def run(source, archive, out):
    data = load(source, archive)
    train = data.loc[data.prefix.eq(108) & data.train & ~data.chosen]
    test = data.loc[~data.train].copy()
    out.mkdir(parents=True, exist_ok=True)
    scores = []
    for name, expected in predict(train, test).items():
        test["added"] = ~test.chosen & (expected <= [-1, 0, 0]).all(axis=1)
        test[[f"pred_{k}" for k in OUTCOMES]] = expected
        test.to_csv(out / f"{name}.csv", index=False)
        for key, cell in test.groupby(IDS):
            scores.append(dict(zip(IDS, key), method=name, **evaluate(cell)))
    scores = pd.DataFrame(scores)
    scores.to_csv(out / "metrics.csv", index=False)
    verdict = scores.groupby(["seed", "method"]).practical.all().unstack()
    verdict.to_csv(out / "verdict.csv")
    print(verdict)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "archive", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.source, args.archive, args.out)
