"""Paired date-block bounds on F minus H at the frozen common duty."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1160"))
from transfer import METRICS, ROOT, stats

OUT = Path(os.environ.get("E1189_OUT", ROOT / "e1189"))
TABLES = Path(os.environ.get("E1189_TABLES", HERE))
FITS = range(113101, 113109)
SCALES = np.r_[1., stats.LIMIT]


def paths(group, fit, days):
    with (np.load(ROOT / f"e1156/run_{group}_{fit}.npz") as library,
          np.load(ROOT / f"e1157/run_{group}_{fit}.npz") as decisions):
        assert library["digest"] == decisions["digest"]
        np.testing.assert_array_equal(library["day"], decisions["day"])
        dates = library["day"]
        keep = np.isin(dates, days)
        np.testing.assert_array_equal(dates[keep], days)
        indices = np.flatnonzero(np.repeat(keep, 5))
        codes = decisions["real"][:, 0, :][:, indices]
        actions = np.vstack([np.zeros(len(indices), dtype=int), codes])
        values = library["library"][actions, indices]
        return values.reshape(3, len(days), 5, 4).mean(2)


def main():
    lock = json.loads((ROOT / "e1161/locked.json").read_text())
    duty = min(lock[arm]["partial"] for arm in ("F", "H"))
    assert duty == 0.9724473257698553
    with np.load(ROOT / "e1188/adjustment.npz") as ref:
        eligible = ref["days"]
    rows, archive = [], {}
    for group, period, days in [(3, "early", eligible[63:84]), (4, "late", eligible[84:])]:
        weights = stats.weights(days)
        fits = np.stack([paths(group, fit, days) for fit in FITS])
        archive[period + "_days"] = days
        archive[period + "_paths"] = fits
        for name, daily in zip(["ensemble", *map(str, FITS)], [fits.mean(0), *fits]):
            neutral, f, h = daily
            diff = duty * (f - h)
            curves = weights @ diff
            curves[:, 0] *= -100 / (weights @ neutral[:, 0])
            lo, hi = np.quantile(curves[1:], [.05, .95], axis=0)
            for i, (metric, scale) in enumerate(zip(METRICS, SCALES)):
                extent = max(abs(lo[i]), abs(hi[i]))
                rows.append((period, name, metric, curves[0, i], lo[i], hi[i], scale, extent,
                             extent / scale, extent < scale, int((abs(diff[:, i]) > 1e-10).sum()),
                             len(days), bool(hi[i] == lo[i])))
    table = pd.DataFrame(rows, columns=["period", "fit", "metric", "point", "lo", "hi", "scale",
                                        "extent", "extent_over_scale", "inside", "different_days",
                                        "days", "zero_width"])
    passed = table.groupby("fit").inside.all()
    summary = dict(duty=duty, ensemble_inside=bool(passed["ensemble"]),
                   fits_inside=int(passed.drop("ensemble").sum()), fits=len(FITS),
                   all_inside=bool(passed.all()))
    OUT.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "paths.npz", **archive)
    table.to_csv(TABLES / "bounds.csv", index=False)
    (TABLES / "verdict.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(table[table.fit == "ensemble"].to_string(index=False))
    print(summary)


if __name__ == "__main__":
    main()
