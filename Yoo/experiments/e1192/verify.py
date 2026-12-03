"""Verify raw observation timestamps, member exclusion and all date-block summaries."""
import csv
import json
import sys
from importlib.util import module_from_spec, spec_from_file_location
import numpy as np
import pandas as pd

from envelope import HERE, METRICS, NAMES, OUT, ROOT, TABLES
sys.path.insert(0, str(HERE.parent / "e1161"))
spec = spec_from_file_location("checks", HERE.parent / "e1161/verify.py")
checks = module_from_spec(spec)
spec.loader.exec_module(checks)
sys.path.insert(0, str(HERE.parent / "e1182"))
from support import SOURCE


def main():
    splits = json.loads((HERE.parent / "e30/data_manifest.json").read_text())["splits"]
    forbidden = set(splits["val"] + splits["test"])
    forbidden.update(d for i, d in enumerate(splits["train"]) if i//7 in (3, 7, 11, 15, 19, 23))
    table = pd.read_csv(TABLES / "summary.csv").set_index(["period", "metric", "stat"]).sort_index()
    passed = []
    with np.load(OUT / "envelope.npz") as z:
        allowed = set(np.r_[z["early_days"], z["late_days"]])
        assert len(allowed) == 41 and allowed.isdisjoint(forbidden)
        observed = {}
        with SOURCE.open() as f:
            for record in csv.DictReader(f, delimiter="\t"):
                day, clock = record["DATETIME"].split()
                if day in allowed and pd.Timedelta(clock) == pd.Timedelta(hours=15, minutes=12):
                    assert day not in observed
                    observed[day] = [float(record["NH4"]), max(float(record["DO_"+str(j)]) for j in (1,2,3))]
                if len(observed) == len(allowed):
                    break
        for period, label in [("early", "held"), ("late", "dev_raw")]:
            days = z[period + "_days"]
            target = z[period + "_truth"]
            np.testing.assert_allclose(target, [observed[day] for day in days], rtol=2e-7, atol=1e-7)
            arrays = []
            for fit in range(113101, 113109):
                with np.load(ROOT / f"e1170/{label}_{fit}.npz") as lib:
                    keep = np.array([d not in forbidden for d in lib["day"]])
                    np.testing.assert_array_equal(days, lib["day"][keep])
                    values = lib["full"][keep, :, 12-1]
                    arrays.append(np.stack([values[...,0], np.maximum.reduce(values[...,2:5], axis=-1)], -1))
            np.testing.assert_array_equal(z[period + "_pred"], arrays)
            cube = np.array(arrays)
            all_above = np.zeros(2, int)
            for k, metric in enumerate(METRICS):
                daily = []
                for d in range(len(days)):
                    vals = cube[:, d, :, k].astype(float)
                    y = float(target[d, k])
                    all_above[k] += int(y > vals.max())
                    folded = []
                    for f in range(8):
                        sorted_donors = np.sort(np.delete(vals, f, axis=0).ravel())
                        test = np.r_[y, vals[f]]
                        high = sorted_donors.searchsorted(test, side="left") == len(sorted_donors)
                        low = sorted_donors.searchsorted(test, side="right") == 0
                        m = np.column_stack([high*100, low*100, (~(high|low))*100,
                                             np.maximum(0, test-sorted_donors[-1])])
                        folded.append([m[0], m[1:].mean(0)])
                    daily.append(np.mean(folded, axis=0))
                a, b = np.swapaxes(daily, 0, 1)
                curves = [np.average(a-b, weights=w, axis=0) for w in checks.bootstrap_days(days.astype("datetime64[D]"))]
                lo, hi = np.percentile(curves[1:], [2.5,97.5], axis=0)
                ref = table.loc[(period, metric)].loc[list(NAMES)]
                np.testing.assert_allclose(ref, np.stack([a.mean(0), b.mean(0), curves[0], lo, hi], 1), atol=1e-10)
                if k == 0:
                    passed.append(bool(lo[0] > 0))
            np.testing.assert_array_equal(all_above, z[period + "_above_all"])
    verdict = json.loads((TABLES / "verdict.json").read_text())
    assert verdict["both_positive"] == all(passed) and verdict["periods_with_positive_lower_bound"] == sum(passed)
    print("Verified original 15:12 measurements for 41 dates, all 40 paths, 16 summary rows and verdict.")


if __name__ == "__main__":
    main()
