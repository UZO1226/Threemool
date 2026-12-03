"""Count original requests and compare the first request with adjacent fixed thresholds."""
import json
import numpy as np
from first_cut import HERE, ROOT, stats

p = json.loads((HERE.parent / "e1161/locked.json").read_text())["H"]["partial"]
with np.load(ROOT / "e1195/first_cut.npz") as run:
    for group, period in [(3, "early"), (4, "late")]:
        days = run[period + "_days"]
        counts = []
        for fit in range(113101, 113109):
            with np.load(ROOT / f"e1157/run_{group}_{fit}.npz") as f:
                counts.extend(f["real"][0, 0, np.isin(f["day"], days).repeat(5)])
        bits = (np.array(counts)[:, None].astype(int) >> np.arange(6)) % 2
        first = np.bincount(bits[bits.any(1)].argmax(1), minlength=6)
        print(period, "requests per path", bits.sum(1).mean(), "first slots", first)
    weights = stats.weights(days)
    base, full, first = np.einsum("bd,kdm->kbm", weights, run["late_runs"].mean(0))
    first = p * (first - base)
    full = full - base
    line = first[:, 0] / full[:, 0] * full[:, 1]
curves = []
for fit in range(113101, 113109):
    with np.load(ROOT / f"e1166/fit_{fit}.npz") as z:
        assert z["arm"][0] == "F" and z["world"][0] == "recorded"
        keep = np.isin(z["day"], days)
        np.testing.assert_array_equal(z["day"][keep], days)
        fixed = z["metrics"][0, 0].reshape(9, 27, 5, 4).mean(2)
        curves.append(fixed[:, keep])
curve = np.einsum("bd,qdm->bqm", weights, np.mean(curves, axis=0)) - base[:, None]
np.testing.assert_allclose(curve[:, 6], full, atol=1e-7)
points = np.concatenate([np.zeros_like(curve[:, :1]), curve], axis=1)
adjacent = []
for points_b, target in zip(points, first[:, 0]):
    j = np.flatnonzero(points_b[:, 0] <= target)[0]
    left, right = points_b[j-1:j+1]
    frac = (target-left[0]) / (right[0]-left[0])
    adjacent.append((1-frac)*left[1] + frac*right[1])
for name, values in [("first minus curve", first[:, 1]-adjacent), ("line minus curve", line-adjacent)]:
    print(name, values[0], np.quantile(values[1:], [.025,.975]))
