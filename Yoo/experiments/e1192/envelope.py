"""Compare logged measurements and omitted model members against the same bounds."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1160"))
from transfer import ROOT, stats

OUT = Path(os.environ.get("E1192_OUT", ROOT / "e1192"))
TABLES = Path(os.environ.get("E1192_TABLES", HERE))
METRICS = ("nh4", "max_do")
NAMES = ("above_pct", "below_pct", "inside_pct", "above_amount")


def two_metrics(states):
    return np.stack([states[..., 0], states[..., 2:5].max(-1)], axis=-1)


def indicators(values, low, high):
    above = values > high
    below = values < low
    return np.stack([100.*above, 100.*below, 100.*(~(above | below)),
                     np.maximum(values-high, 0)], axis=-1)


def main():
    archive, rows, primary = {}, [], []
    with np.load(ROOT / "e1191/transfer.npz") as ref:
        for period, label in [("early", "held"), ("late", "dev_raw")]:
            days = ref[period + "_days"]
            predictions = []
            for fit in range(113101, 113109):
                with np.load(ROOT / f"e1170/{label}_{fit}.npz") as z:
                    keep = np.isin(z["day"], days)
                    np.testing.assert_array_equal(z["day"][keep], days)
                    truth = two_metrics(z["truth"][keep, 60])
                    if predictions:
                        np.testing.assert_array_equal(truth, measured)
                    measured = truth
                    predictions.append(two_metrics(z["full"][keep, :, 11]))
            cube = np.stack(predictions).astype(float)  # fit, day, member, metric
            assert np.isfinite(cube).all() and np.isfinite(measured).all()
            fold_measured, fold_omitted = [], []
            for fit in range(8):
                donor = cube[np.arange(8) != fit]
                low, high = donor.min((0, 2)), donor.max((0, 2))
                fold_measured.append(indicators(measured, low, high))
                fold_omitted.append(indicators(cube[fit], low[:, None], high[:, None]).mean(1))
            actual, omitted = np.mean(fold_measured, axis=0), np.mean(fold_omitted, axis=0)
            all_above = (measured > cube.max((0, 2))).sum(0)
            diff = actual - omitted
            w = stats.weights(days)
            for k, metric in enumerate(METRICS):
                for i, name in enumerate(NAMES):
                    curve = w @ diff[:, k, i]
                    lo, hi = np.quantile(curve[1:], [.025, .975])
                    rows.append([period, metric, name, actual[:, k, i].mean(),
                                 omitted[:, k, i].mean(), curve[0], lo, hi])
                    if k == 0 and i == 0:
                        primary.append(bool(lo > 0))
            archive[period + "_days"] = days
            archive[period + "_pred"] = cube
            archive[period + "_truth"] = measured
            archive[period + "_above_all"] = all_above
            print(period, "observations above all 40", all_above, "of", len(days))
    table = pd.DataFrame(rows, columns=["period", "metric", "stat", "measured", "omitted", "difference", "lo", "hi"])
    result = {"periods_with_positive_lower_bound": sum(primary), "both_positive": all(primary)}
    TABLES.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    table.to_csv(TABLES / "summary.csv", index=False)
    np.savez_compressed(OUT / "envelope.npz", **archive)
    (TABLES / "verdict.json").write_text(json.dumps(result, indent=2) + "\n")
    print(table.to_string(index=False))
    print(result)


if __name__ == "__main__":
    main()
