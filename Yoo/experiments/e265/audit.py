"""Independently verify direct selections and threshold classifications using per-day recordings."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e264"))
from report import read_scores


def audit(out):
    classifications = []
    for seed in range(10, 15):
        folder = out / f"s{seed}"
        head = pd.read_csv(folder / "weights.csv", float_precision="round_trip").iloc[0]
        curves = pd.read_csv(folder / "candidates.csv")
        coords = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0), (0, -1, 0), (0, 0, -1)]
        eligible = {}
        for q in coords:
            valid = []
            predicted = []
            gains = []
            for world in ("raw", "refit"):
                zero = read_scores(folder, "fit", world, coords[0])
                measured = read_scores(folder, "fit", world, q)
                opposite = read_scores(folder, "fit", world, tuple(-v for v in q))
                d = (measured - zero).mean()
                linear = (measured - opposite).mean()/2
                gain = -100 * d.air / zero.air.mean()
                valid.append(max(d.nh, d.do) <= 1e-7)
                predicted.append(max(linear.nh, linear.do) <= 1e-7)
                gains.append(gain)
                record = curves.loc[(curves.world == world) & curves[["bias", "pc1", "pc2"]].eq(q).all(axis=1)]
                np.testing.assert_allclose(record[["nh","do","predicted_nh","predicted_do","saving_pct"]].iloc[0],
                                           [d.nh, d.do, linear.nh, linear.do, gain], rtol=0, atol=1e-7)
                if q != coords[0]:
                    classifications.append(dict(seed=seed, scope=world, observed=valid[-1], predicted=predicted[-1]))
            if q != coords[0]:
                classifications.append(dict(seed=seed, scope="both", observed=all(valid), predicted=all(predicted)))
            if all(valid):
                eligible[q] = min(gains)
        threshold = max(eligible.values()) - 1e-8
        selected = next(q for q in coords if q in eligible and eligible[q] >= threshold)
        np.testing.assert_array_equal(head[["initial_bias","initial_pc1","initial_pc2"]].astype(float), selected)
        best = np.zeros(3)
        if any(selected):
            for scale in (1., .5, .25):
                candidate = np.array(selected) * scale
                kept = []
                for w in ("raw", "refit"):
                    zero = read_scores(folder, "check", w, np.zeros(3))
                    proposed = read_scores(folder, "check", w, candidate)
                    diff = (proposed - zero).mean()
                    kept.append(diff.air < 0 and max(diff.nh, diff.do) <= 1e-7)
                if all(kept):
                    best = candidate
                    break
        np.testing.assert_array_equal(head[["bias","pc1","pc2"]].astype(float), best)
        metrics = pd.read_csv(folder / "metrics.csv")
        for row in metrics.itertuples():
            zero = read_scores(folder, row.period, row.world, np.zeros(3))
            chosen = read_scores(folder, row.period, row.world, best)
            delta = (chosen - zero).mean()
            np.testing.assert_allclose([row.air, row.nh, row.do, row.saving_pct],
                                       [*delta, -100 * delta.air / zero.air.mean()], rtol=0, atol=1e-7)
    classes = pd.DataFrame(classifications)
    results = classes.groupby(["scope", "predicted", "observed"]).size().rename("candidates").reset_index()
    assert results.groupby("scope").candidates.sum().eq(30).all()
    results.to_csv(out / "eligibility.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    audit(p.parse_args().out)
