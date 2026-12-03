"""Recompute bounds from the original measurement clock and per-fit replay paths."""
import csv
from importlib.util import module_from_spec, spec_from_file_location
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import mean_pinball_loss
from margins import HERE, MODES, OUT, ROOT, TABLES

sys.path.insert(0, str(HERE.parent / "e1182"))
from support import SOURCE
sys.path.insert(0, str(HERE.parent / "e1161"))
spec = spec_from_file_location("checks", HERE.parent / "e1161/verify.py")
checks = module_from_spec(spec)
spec.loader.exec_module(checks)


def main():
    split = json.loads((HERE.parent / "e30/data_manifest.json").read_text())["splits"]
    forbidden = set(split["val"] + split["test"])
    forbidden.update(d for i, d in enumerate(split["train"]) if i//7 in (3,7,11,15,19,23))
    inputs = []
    for stage in ("held", "dev_raw"):
        pred = []
        for fit in range(113101, 113109):
            with np.load(ROOT / f"e1170/{stage}_{fit}.npz") as z:
                keep = np.array([d not in forbidden for d in z["day"]])
                dates = z["day"][keep]
                pred.extend(z["full"][keep,:,11,0].T)
        inputs.append((dates, np.array(pred, dtype=float)))
    assert [len(days) for days, _ in inputs] == [21, 20]
    allowed = set(np.r_[inputs[0][0], inputs[1][0]])
    observed = {}
    with SOURCE.open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            day, clock = row["DATETIME"].split()
            if day not in allowed:
                continue
            minutes = pd.Timedelta(clock).total_seconds()/60
            if minutes in (732,912):
                observed[day,minutes] = float(row["NH4"])
            if len(observed) == 2*len(allowed):
                break
    coeff = []
    summary = pd.read_csv(TABLES / "summary.csv").set_index("mode")
    lock = json.loads((OUT / "locked.json").read_text())
    for stage, (days, predictions) in enumerate(inputs):
        y = np.array([observed[day,912] for day in days])
        noon = np.array([observed[day,732] for day in days])
        mean = predictions.mean(0)
        spread = np.maximum(predictions.std(0), .01)
        errors = [y - mean, (y - mean)/spread, y - noon]
        if stage == 0:
            coeff = [sorted(d)[19] for d in errors]
            np.testing.assert_allclose(coeff, [lock["coefficients"][m] for m in MODES])
            continue
        bounds = [mean + coeff[0], mean + coeff[1]*spread, noon + coeff[2]]
        with np.load(OUT / "evaluation.npz") as z:
            np.testing.assert_array_equal(z["days"], days)
            np.testing.assert_allclose(z["y"], y, rtol=0, atol=1e-14)
            np.testing.assert_allclose(z["upper"], bounds)
            losses = np.array([[mean_pinball_loss([a],[b],alpha=.9) for a,b in zip(y,bound)] for bound in bounds])
            np.testing.assert_allclose(losses, z["losses"], atol=1e-12)
        for i, mode in enumerate(MODES):
            gaps = [np.average(losses[i] - losses[0], weights=w) for w in checks.bootstrap_days(days.astype("datetime64[D]"))]
            rows = [coeff[i], sum(y <= bounds[i]), len(y), np.mean(bounds[i]), losses[i].mean(), gaps[0],
                    *np.percentile(gaps[1:], [2.5,97.5])]
            np.testing.assert_allclose(rows, summary.loc[mode], atol=1e-12)
        verdict = json.loads((TABLES / "verdict.json").read_text())
        row = summary.loc["scaled"]
        assert verdict["scaled_coverage_reached"] == (row.covered >= 18)
        assert verdict["scaled_loss_lower"] == (row.hi < 0)
        assert verdict["passed"] == (row.covered >= 18 and row.hi < 0)
    print("Verified 82 source timestamps, 40 trajectories per date, 3 fixed coefficients, 60 bounds and joint decision.")


if __name__ == "__main__":
    main()
