"""Bound the average improvement possible with any use of the already trained output heads."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import eye, kron

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e269"))
from daily_policy import WORLDS, library


def bound(record):
    n, arms, _ = record.shape
    delta = record - record[:, :1]
    c = delta[:, :, 0]
    costs = delta[:, :, 1:]
    eq = kron(eye(n), np.ones((1, arms)), format="csr")
    result = linprog(c.ravel()/n, A_ub=costs.reshape(-1, 2).T/n, b_ub=[0., 0.],
                     A_eq=eq, b_eq=np.ones(n), bounds=(0, None), method="highs")
    assert result.success, result.message
    weight = result.x.reshape(n, arms)
    np.testing.assert_allclose(weight.sum(axis=1), 1., atol=1e-8, rtol=0)
    assert weight.min() >= -1e-8
    result_delta = (delta * weight[:, :, None]).sum(axis=1).mean(axis=0)
    assert (result_delta[1:] <= 1e-7).all()
    # For any feasible policy the penalized per-episode minimum is a lower bound on its air change.
    penalty = -np.asarray(result.ineqlin.marginals)
    assert penalty.min() >= -1e-8
    dual = (c + costs @ penalty).min(axis=1).mean()
    np.testing.assert_allclose([result_delta[0], dual], result.fun, atol=1e-6, rtol=0)
    fixed = delta.mean(axis=0)
    feasible = (fixed[:, 1:] <= 0.).all(axis=1)
    assert result.fun <= min(fixed[feasible, 0]) + 1e-6
    base = record[:, 0, 0].mean()
    return dict(saving_pct=-100 * result_delta[0]/base, upper_pct=-100*dual/base,
                air=result_delta[0], nh=result_delta[1], do=result_delta[2],
                nh_multiplier=penalty[0], do_multiplier=penalty[1])


def run(root, out):
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for seed in range(10, 15):
        names, paths = library(root, seed)
        for period in ("early","late"):
            for world in WORLDS:
                data = paths[period,world][20:].reshape(100,len(names),3)
                rows.append(dict(seed=seed, period=period, world=world, **bound(data)))
    df = pd.DataFrame(rows)
    df["possible"] = df.upper_pct >= .5 - 1e-9
    df.to_csv(out / "oracle.csv", index=False)
    return df.groupby("seed").possible.all()


def toy():
    x = np.array([[[100., 4., 3.], [90., 5., 1.]],
                  [[100., 4., 3.], [91., 3., 5.]]])
    np.testing.assert_allclose(bound(x)["saving_pct"], 9.5)
    x[:, 1, 1:] = x[:, 0, 1:] + 1
    np.testing.assert_allclose(bound(x)["upper_pct"], 0., atol=1e-8)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    toy()
    print(run(args.root, args.out))
