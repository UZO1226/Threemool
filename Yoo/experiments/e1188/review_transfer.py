"""Reconstruct reviewer-selected sensitivities separately from the registered comparison."""
from itertools import product

import numpy as np

from adjustment import ROOT, outcomes, precision


def check():
    days, raw = precision.support.read()
    y = outcomes(raw)
    with np.load(ROOT / "e1188/adjustment.npz") as saved:
        np.testing.assert_array_equal(days, saved["days"])
        np.testing.assert_allclose(y, saved["y"])
        pairs = saved["fit_pairs"]
        for name, x in (("first", raw[:, 0, 5:6]), ("daily", raw[:, :, 5:6].mean(1)),
                        ("daily_flow_temp", raw[:, :, 5:7].mean(1))):
            dx = x[pairs[:, 1]] - x[pairs[:, 0]]
            dy = y[pairs[:, 1]] - y[pairs[:, 0]]
            coef = np.linalg.lstsq(dx, dy, rcond=None)[0]
            residual = y - x @ coef
            print(name, "slopes", coef, "training correlations",
                  np.corrcoef(dx[:, 0], dy.T)[0, 1:], "SS reduction",
                  1 - ((dy - dx @ coef)**2).sum(0) / (dy**2).sum(0))
            for period in ("early", "late"):
                pair = saved[period + "_pairs"]
                diff = y[pair[:, 1]] - y[pair[:, 0]]
                corr = np.corrcoef(x[pair[:, 1], 0] - x[pair[:, 0], 0], diff.T)[0, 1:]
                results = []
                for labels in product((0, 1), repeat=len(pair)):
                    idx = np.arange(len(pair))
                    a, b = pair[idx, labels], pair[idx, 1 - np.array(labels)]
                    delta = (residual[a] - residual[b]).mean(0)
                    delta[0] *= -100 / y[b, 0].mean()
                    results.append(delta)
                if name == "first":
                    np.testing.assert_allclose(results, saved[period + "_adjusted"], atol=1e-10)
                print(period, "correlations", corr, "q95",
                      np.quantile(results, .95, axis=0, method="inverted_cdf"))


if __name__ == "__main__":
    check()
