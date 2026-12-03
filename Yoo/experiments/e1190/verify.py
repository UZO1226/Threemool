"""Use explicit bit-clearing and setting to check all candidates and paired date outputs."""
from importlib.util import module_from_spec, spec_from_file_location
import sys
import json
import numpy as np
import pandas as pd

from exchange import ROOT, HERE, OUT, TABLES, METRICS, MODES, FITS

sys.path.insert(0, str(HERE.parent / "e1161"))
spec = spec_from_file_location("checks1161", HERE.parent / "e1161/verify.py")
checks = module_from_spec(spec)
spec.loader.exec_module(checks)


def main():
    table = pd.read_csv(TABLES / "summary.csv").set_index(["period", "mode", "metric"]).sort_index()
    verdict = json.loads((TABLES / "verdict.json").read_text())
    splits = json.loads((HERE.parent / "e30/data_manifest.json").read_text())["splits"]
    excluded = set(splits["val"] + splits["test"])
    excluded.update(d for i, d in enumerate(splits["train"]) if i // 7 in (3, 7, 11, 15, 19, 23))
    p = min(json.loads((HERE.parent / "e1161/locked.json").read_text())[x]["partial"] for x in ("F", "H"))
    passes = 0
    with np.load(OUT / "exchange.npz") as z:
        for group, period in [(3, "early"), (4, "late")]:
            days = z[period + "_days"]
            result = []
            neutral = []
            for j, fit in enumerate(FITS):
                with (np.load(ROOT / f"e1156/run_{group}_{fit}.npz") as lib,
                      np.load(ROOT / f"e1157/run_{group}_{fit}.npz") as selects):
                    mask = np.array([d not in excluded for d in lib["day"]])
                    np.testing.assert_array_equal(days, lib["day"][mask])
                    ids = np.flatnonzero(mask.repeat(5))
                    data = lib["library"][:, ids, :]
                    anchors = selects["real"][0, 0, ids]
                fit_result = []
                for idx, start in enumerate(anchors):
                    choices = [start] + sorted([start - (1 << a) + (1 << b)
                              for a in range(6) if (start >> a) & 1
                              for b in range(6) if not (start >> b) & 1])
                    quality = [c for c in choices if all(data[c, idx, 1:] <= data[start, idx, 1:] + 1e-10)]
                    codes = [start, min(quality, key=lambda c: data[c, idx, 0]),
                             min(choices, key=lambda c: data[c, idx, 0])]
                    np.testing.assert_array_equal(codes, z[period + "_schedules"][j, :, idx // 5, idx % 5])
                    fit_result.append(data[codes, idx])
                result.append(np.array(fit_result).reshape(len(days), 5, 3, 4).mean(1))
                neutral.append(data[0].reshape(len(days), 5, 4).mean(1))
            mean = np.mean(result, axis=0)
            base = np.mean(neutral, axis=0)
            np.testing.assert_allclose(mean.transpose(1, 0, 2), z[period + "_daily"])
            curves = []
            for counts in checks.bootstrap_days(days.astype("datetime64[D]")):
                point = np.average(mean, weights=counts, axis=0)
                gap = p * (point - point[0])
                gap[:, 0] *= -100 / np.average(base[:, 0], weights=counts)
                curves.append(gap)
            low, high = np.quantile(curves[1:], [.025, .975], axis=0)
            for i, name in enumerate(MODES):
                rows = table.loc[(period, name)].loc[list(METRICS)]
                np.testing.assert_allclose(rows[["point","lo","hi"]], np.stack([curves[0][i],low[i],high[i]],1), atol=1e-10)
                schedule = z[period + "_schedules"]
                np.testing.assert_allclose(rows.changed_fraction_active, np.mean(schedule[:, i] != schedule[:, 0]))
            passes += int(curves[0][1, 0] >= 1)
    assert passes == verdict["periods_reaching_one_pp"] and (passes == 2) == verdict["both_reach_one_pp"]
    print("1640 F schedules, both optima, 24 metric rows and registered verdict verified.")


if __name__ == "__main__":
    main()
