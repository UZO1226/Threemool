"""Check the reviewer's post hoc residual diagnostics and constant upper forecast."""
import numpy as np
from scipy.stats import spearmanr
from margins import OUT, inputs, stats


def main():
    for period in ("early", "late"):
        days, y, center, scale = inputs(period)
        residual = y - center[0]
        sd = scale[1]
        print(period, "Spearman absolute and signed", spearmanr(sd, abs(residual)).statistic,
              spearmanr(sd, residual).statistic, "residual mean sd max", residual.mean(),
              residual.std(), residual.max())
        if period == "early":
            constant = np.sort(y)[19]
            continue
        with np.load(OUT / "evaluation.npz") as z:
            np.testing.assert_array_equal(y, z["y"])
            upper = z["upper"]
            err = y-constant
            loss = np.maximum(.9*err, -.1*err)
            gap = stats.weights(days) @ (loss-z["losses"][0])
            print("constant, coverage, loss, gap and interval", constant, (err<=0).sum(),
                  loss.mean(), gap[0], np.quantile(gap[1:],[.025,.975]))
            print("fixed above 4, measured above 4, max", (upper[0]>4).sum(), (y>4).sum(), y.max())
            print("late empirical rank18 vs adjusted rank19", np.sort(residual)[[17,18]])
            lost = np.flatnonzero(y>upper[1])
            print("scaled misses", list(zip(days[lost],sd[lost],residual[lost])), "mean sd", sd.mean())


if __name__ == "__main__":
    main()
