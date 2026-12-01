"""Check the fitted policy-only weights by enumerating vertices without an LP solver."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


def check(root, out):
    # This independently archived date-level table was verified against the recordings in e255.
    daily = pd.read_csv(root / "e255_portfolio/daily.csv")
    values = daily.query("prefix == 108 and scale == 1000")
    train_days = sorted(values.day.unique())[:20]
    train = values[values.day.isin(train_days)]
    assert train.groupby(["seed", "model"]).size().eq(20).all()
    avg = train.groupby(["seed", "model"])[["air", "nh", "do"]].mean()
    grid = pd.MultiIndex.from_product([range(10, 15), ("raw", "refit")], names=["seed", "model"])
    a = avg.loc[grid].to_numpy().reshape(5, 2, 3)
    rules = pd.read_csv(out / "weights.csv")
    for index, seed in enumerate(range(10, 15)):
        delta = a - a[index]
        gain = -100 * delta[:, :, 0] / a[index, :, 0]
        # Five probabilities and the common guaranteed gain, with one equality and five tight bounds.
        limits = np.vstack([np.column_stack([-np.eye(5), np.zeros(5)]),
                            np.column_stack([delta[:, :, 1:].reshape(5, 4).T, np.zeros(4)]),
                            np.column_stack([-gain.T, np.ones(2)])])
        best = -np.inf
        for tight in combinations(range(len(limits)), 5):
            matrix = np.vstack([np.r_[np.ones(5), 0.], limits[list(tight)]])
            if np.linalg.matrix_rank(matrix) < 6:
                continue
            x = np.linalg.solve(matrix, [1., 0., 0., 0., 0., 0.])
            if (limits @ x).max() <= 1e-7:
                best = max(best, x[-1])
        weights = rules.query("reference_seed == @seed and method == 'mixture'").sort_values("actor_seed").probability
        assert abs(weights.sum() - 1) < 1e-10 and weights.min() >= -1e-12
        measured = weights @ gain
        np.testing.assert_allclose(measured.min(), best, rtol=0, atol=1e-7)
        assert (limits @ np.r_[weights, best]).max() <= 1e-7
    print("All five training optima verified against independently aggregated episodes and all vertices.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    check(args.root, args.out)
