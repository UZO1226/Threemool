"""Check the two-leaf optimum geometrically from archived step-level trajectories."""
import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd


def vertices(water, gains):
    lines = [([1., 0.], 0.), ([1., 0.], 1.), ([0., 1.], 0.), ([0., 1.], 1.)]
    lines.extend((normal, 0.) for normal in water)
    # The smaller of two linear savings functions changes slope on this line.
    lines.append((gains[1] - gains[0], 0.))
    for (a, b), (c, d) in combinations(lines, 2):
        matrix = np.array([a, c])
        if np.linalg.matrix_rank(matrix) == 2:
            yield np.linalg.solve(matrix, [b, d])


def audit(root, raw):
    stored = pd.read_csv(root / "e261_fraction/rules.csv").set_index(["seed", "method"])
    table = pd.read_csv(raw, sep="\t", parse_dates=["DATETIME"]).set_index("DATETIME")
    first = table.loc[~table.index.normalize().duplicated()].copy()
    first.index = first.index.strftime("%Y-%m-%d")
    first["max_do"] = first[["DO_1", "DO_2", "DO_3"]].max(axis=1)
    for seed in range(10, 15):
        banks = []
        for world in ("raw", "refit"):
            ends = []
            for scale in (1000, 900):
                path = root / "e201" / world / f"p108_s{seed}" / f"shield_actor_{scale}.npz"
                with np.load(path) as f:
                    days = np.unique(f["day"])[:20]
                    totals = []
                    for day in days:
                        sel = f["day"] == day
                        assert sel.sum() == 5
                        totals.append([.25 * f["air"][sel].sum() / 5,
                                       15 * (f["nh4"][sel] > 4).sum() / 5,
                                       15 * (f["max_do"][sel] > 2).sum() / 5])
                ends.append(np.array(totals))
            diff = ends[1] - ends[0]
            diff[:, 0] *= -100 / ends[0][:, 0].mean()
            banks.append(diff)
        sensor = first.loc[days, ["NH4", "max_do", "Q_inf", "Temp"]]
        splits = [np.zeros(20, dtype=bool)]
        for _, values in sensor.items():
            for cut in values.quantile([.25, .5, .75]):
                right = (values > cut).to_numpy()
                if min(right.sum(), (~right).sum()) >= 5:
                    splits.append(right)
        optimum = dict.fromkeys(("constant", "deterministic", "conditional"), 0.)
        for i, right in enumerate(splits):
            directions = np.stack([[d[~right].sum(0) / 20, d[right].sum(0) / 20] for d in banks])
            gains = directions[:, :, 0]
            water = directions[:, :, 1:].transpose(0, 2, 1).reshape(4, 2)
            for rates in vertices(water, gains):
                if min(rates) < -1e-9 or max(rates) > 1 + 1e-9 or (water @ rates).max() > 1e-8:
                    continue
                value = (gains @ rates).min()
                optimum["conditional"] = max(optimum["conditional"], value)
                if i == 0:
                    optimum["constant"] = max(optimum["constant"], value)
            for p in product((0., 1.), repeat=2):
                if (water @ p).max() <= 1e-8:
                    optimum["deterministic"] = max(optimum["deterministic"], (gains @ p).min())
        for method, best in optimum.items():
            np.testing.assert_allclose(stored.loc[(seed, method), "train_gain"], best, atol=1e-7)
    print("Verified 15 training optima using original step-level outcomes and polygon vertices.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    audit(args.root, args.raw)
