"""Enumerate the swaps per target, summing explicit source paths for each candidate."""
from importlib.util import module_from_spec, spec_from_file_location
import json
import sys
import numpy as np
import pandas as pd
from transfer_check import FITS, HERE, METRICS, MODES, OUT, ROOT, TABLES

sys.path.insert(0, str(HERE.parent / "e1161"))
spec = spec_from_file_location("checks", HERE.parent / "e1161/verify.py")
checks = module_from_spec(spec)
spec.loader.exec_module(checks)


def select(worlds, candidates):
    means = worlds[:, candidates].mean(0)
    allowed = np.all(means[:, 1:] <= means[0, 1:] + 1e-10, axis=1)
    return candidates[np.where(allowed, means[:, 0], np.inf).argmin()]


def verify():
    manifest = json.loads((HERE.parent / "e30/data_manifest.json").read_text())["splits"]
    excluded = set(manifest["test"] + manifest["val"])
    excluded.update(d for i, d in enumerate(manifest["train"]) if i//7 in (3,7,11,15,19,23))
    report = pd.read_csv(TABLES / "summary.csv").set_index(["period", "mode", "metric"]).sort_index()
    result = json.loads((TABLES / "verdict.json").read_text())
    p = json.loads((HERE.parent / "e1161/locked.json").read_text())["H"]["partial"]
    passed = 0
    with np.load(OUT / "transfer.npz") as z:
        for group, period in [(3, "early"), (4, "late")]:
            tables = []
            actions = []
            days = z[period + "_days"]
            for fit in FITS:
                with (np.load(ROOT / f"e1156/run_{group}_{fit}.npz") as sim,
                      np.load(ROOT / f"e1157/run_{group}_{fit}.npz") as policy):
                    mask = np.array([day not in excluded for day in sim["day"]])
                    np.testing.assert_array_equal(sim["day"][mask], days)
                    tables.append(sim["library"][:, mask.repeat(5)].reshape(64, len(days), 5, 4))
                    actions.append(policy["real"][0, 0].reshape(27, 5)[mask])
            cube = np.stack(tables).transpose(2, 0, 3, 1, 4).reshape(len(days), 40, 64, 4)
            anchors = np.stack(actions, axis=1).reshape(len(days), 40)
            saved = z[period + "_schedules"].transpose(3, 0, 1, 2).reshape(len(days), 40, 4)
            outcomes = []
            for d, day in enumerate(cube):
                daily = []
                for k, base in enumerate(anchors[d]):
                    swaps = sorted(base ^ (1 << a) ^ (1 << b) for a in range(6) if base & (1 << a)
                                   for b in range(6) if not base & (1 << b))
                    candidates = np.array([base, *swaps])
                    sibling = [i for i in range(40) if i != k and i//5 == k//5]
                    other = [i for i in range(40) if i//5 != k//5]
                    picks = [base] + [select(day[ids], candidates) for ids in ([k], sibling, other)]
                    np.testing.assert_array_equal(picks, saved[d, k])
                    daily.append(day[k, picks] - day[k, base])
                outcomes.append(daily)
            diff = np.array(outcomes)
            neutral = cube[:, :, 0, 0].mean(1)
            np.testing.assert_allclose(neutral, z[period + "_neutral"])
            np.testing.assert_allclose(diff.reshape(len(days), 8, 5, 4, 4).transpose(1,2,3,0,4),
                                       z[period + "_delta"])
            curves = []
            for weights in checks.bootstrap_days(days.astype("datetime64[D]")):
                val = p * np.average(diff.mean(1), weights=weights, axis=0)
                val[:, 0] *= -100/np.average(neutral, weights=weights)
                curves.append(val)
            lo, hi = np.percentile(curves[1:], [2.5, 97.5], axis=0)
            for j, mode in enumerate(MODES):
                block = report.loc[(period, mode)].loc[list(METRICS)]
                np.testing.assert_allclose(block[["point","lo","hi"]], np.stack([curves[0][j], lo[j], hi[j]],1), atol=1e-10)
                np.testing.assert_allclose(block.active_changed, (saved[:,:,j] != anchors).mean())
                np.testing.assert_allclose(block.active_any_quality_increase,
                                           (diff[:,:,j,1:] > 1e-10).any(-1).mean())
            primary = curves[0][-1]
            passed += int(primary[0] >= 1 and np.all(primary[1:] <= 1e-10))
    assert result["periods_passed"] == passed and result["both_pass"] == (passed == 2)
    print("Verified 1,640 targets, 4 assignments each, explicit donor exclusion, 32 summary rows and verdict.")


if __name__ == "__main__":
    verify()
