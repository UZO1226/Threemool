"""Check the daily baseline differences and three water-quality paths independently."""
from pathlib import Path
import numpy as np

root = Path("/home/jio/fcsrl_src/results")
with np.load(root / "e1178/panels.npz") as panel, np.load(root / "e1122/dev_raw_0.npz") as log:
    np.testing.assert_array_equal(panel["days"], log["day"])
    np.testing.assert_array_equal(panel["arms"][:3], ["B", "R", "F"])
    b, r, f = panel["metrics"].mean(axis=(0, 3))[:3]
    diff = b[:, 0] - r[:, 0]
    weights = panel["weight"]
    print("B minus R volume, CI", diff.mean(), np.percentile(weights[1:] @ diff, [2.5, 97.5]))
    print("SD sample/population, Pearson, positive, abs mean, range",
          diff.std(ddof=1), diff.std(), np.corrcoef(b[:, 0], r[:, 0])[0, 1],
          (diff > 0).sum(), abs(diff).mean(), [diff.min(), diff.max()])
    for group in (slice(13), slice(13, None)):
        print("F savings vs R (%)", 100 * (1 - f[group, 0].sum() / r[group, 0].sum()))
    states = log["state"][:, 1:]
    for arr in [states, log["state"]]:
        print("actual", arr.shape[1], arr[..., 0].mean(), 15 * (arr[..., 0] > 4).sum(1).mean(),
              15 * (arr[..., 2:].max(-1) > 2).sum(1).mean())
    print("replay and neutral water", r[:, 1:].mean(0), b[:, 1:].mean(0))
