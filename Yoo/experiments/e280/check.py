"""Verify the reported line choices from episode costs and independent Lagrange interpolation."""
import argparse
from pathlib import Path

import numpy as np

from interior import ARMS, best_on_lines, candidate_pool
from audit import audit_extra, report


def interpolated(delta, ray, sizes, method):
    t = np.asarray(sizes)[..., None, None]
    if ray < 0:
        return np.zeros_like(delta[0])*t
    if method == "chord":
        return t * delta[ray]
    return t*(t+1)/2*delta[ray] + t*(t-1)/2*delta[ray ^ 1]


def audit_lines(folder, pool, seed, rules):
    dirs, costs, sources = candidate_pool(pool, seed)
    delta = costs[1:] - costs[0]
    grid = np.linspace(0., 1., 10001)
    with np.load(folder / "fit.npz") as f:
        np.testing.assert_array_equal(f["methods"], ARMS)
        np.testing.assert_array_equal(f["directions"], dirs)
        np.testing.assert_array_equal(f["costs"], costs)
        for j, arm in enumerate(ARMS):
            index, t, gain, _ = best_on_lines(costs, arm)
            np.testing.assert_array_equal([index, t, gain], [f["rays"][j], f["sizes"][j], f["gains"][j]])
            estimate = interpolated(delta, index, t, arm)
            np.testing.assert_allclose(estimate, f["forecasts"][j], atol=1e-9)
            np.testing.assert_allclose((-100*estimate[:,0]/costs[0,:,0]).min(), gain, atol=1e-9)
            assert np.all(estimate[:,1:] <= np.array([0.,0.,.05]) + 1e-9)
            for i in range(8):
                values = interpolated(delta, i, grid, arm)
                np.testing.assert_array_equal(values[0], 0.)
                np.testing.assert_allclose(values[-1], delta[i], atol=1e-10)
                feasible = np.all(values[:,:,1:] <= [0.,0.,.05], axis=(1,2))
                possible = (-100*values[:,:,0]/costs[0,:,0]).min(axis=1)
                assert possible[feasible].max() <= gain + 1.1e-8
            audit_extra(folder, arm, t*dirs[index+1], estimate, "predicted", dirs, costs, sources[0][0], rules)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, choices=range(10,15))
    args = parser.parse_args()
    report(args.pool, args.out, [args.seed] if args.seed else range(10,15), args.seed is None, ARMS, audit_lines)
