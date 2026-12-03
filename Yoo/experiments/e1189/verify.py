"""Rebuild contrasts from archived daily tables, using explicit mixed-policy outcomes."""
import json

import numpy as np
import pandas as pd

from bounds import FITS, HERE, METRICS, OUT, ROOT, TABLES
import sys
sys.path.insert(0, str(HERE.parent / "e1161"))
from importlib.util import module_from_spec, spec_from_file_location

spec = spec_from_file_location("old_checker", HERE.parent / "e1161/verify.py")
old = module_from_spec(spec)
spec.loader.exec_module(old)


def verify():
    splits = json.loads((HERE.parent / "e30/data_manifest.json").read_text())["splits"]
    excluded = set(splits["val"] + splits["test"])
    excluded.update(d for i, d in enumerate(splits["train"]) if i // 7 in (3, 7, 11, 15, 19, 23))
    tab = pd.read_csv(TABLES / "bounds.csv").set_index(["period", "fit", "metric"]).sort_index()
    result = json.loads((TABLES / "verdict.json").read_text())
    checks = {}
    scales = np.array([1, .05, 1860/432, 720/432])
    p = json.loads((HERE.parent / "e1161/locked.json").read_text())["H"]["partial"]
    with np.load(OUT / "paths.npz") as archive:
        for group, period, stage in [(3, "early", "calibration"), (4, "late", "evaluation")]:
            data = []
            for j, fit in enumerate(FITS):
                with np.load(ROOT / f"e1157/run_{group}_{fit}.npz") as z:
                    keep = np.array([d not in excluded for d in z["day"]])
                    dates = z["day"][keep]
                    np.testing.assert_array_equal(dates, archive[period + "_days"])
                    daily = z["panel"][[0, 6, 111]][:, keep]
                    np.testing.assert_allclose(daily, archive[period + "_paths"][j])
                    data.append(daily)
            with np.load(ROOT / f"e1160/{stage}.npz") as ref:
                reference = ref["daily"][[0, 0, 1], [0, 1, 1]][:, keep]
                np.testing.assert_allclose(np.mean(data, axis=0), reference)
            for name, (base, f, h) in zip([*map(str, FITS), "ensemble"], [*data, reference]):
                values = []
                active_f, active_h = (1-p)*base + p*f, (1-p)*base + p*h
                for w in old.bootstrap_days(dates.astype("datetime64[D]")):
                    a, b, neutral = [np.average(x, weights=w, axis=0) for x in (active_f, active_h, base)]
                    delta = a-b
                    delta[0] = 100*(b[0]-a[0])/neutral[0]
                    values.append(delta)
                lo, hi = np.percentile(values[1:], [5, 95], axis=0)
                rows = tab.loc[(period, name)].loc[list(METRICS)]
                np.testing.assert_allclose(rows[["point", "lo", "hi"]], np.stack([values[0], lo, hi], 1), atol=2e-10)
                np.testing.assert_array_equal(rows.different_days, (abs(p*(f-h))>1e-10).sum(0))
                passed = (lo > -scales) & (hi < scales)
                np.testing.assert_array_equal(rows.inside, passed)
                checks.setdefault(name, []).extend(passed)
    assert result["fits_inside"] == sum(all(checks[str(k)]) for k in FITS)
    assert result["ensemble_inside"] == all(checks["ensemble"])
    assert result["all_inside"] == all(all(v) for v in checks.values())
    assert len(tab) == 72
    print("Verified 41 eligible dates, eight fit panels, 72 bounds, common duty and joint decision.")


if __name__ == "__main__":
    verify()
