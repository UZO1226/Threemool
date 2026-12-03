"""Enumerate one active/inactive window exchange around the recorded F schedule."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1160"))
from transfer import METRICS, ROOT, stats

OUT = Path(os.environ.get("E1190_OUT", ROOT / "e1190"))
TABLES = Path(os.environ.get("E1190_TABLES", HERE))
FITS = range(113101, 113109)
MODES = ("original", "quality", "air_only")
POPCOUNT = np.array([int(x).bit_count() for x in range(64)])


def choose(values, original, protect):
    codes = np.arange(64)[:, None]
    count_matches = POPCOUNT[codes] == POPCOUNT[original]
    neighbors = (POPCOUNT[codes ^ original] <= 2) & count_matches
    ids = np.arange(len(original))
    base = values[original, ids]
    if protect:
        neighbors &= (values[:, :, 1:] <= base[:, 1:] + 1e-10).all(2)
    air = np.where(neighbors, values[:, :, 0], np.inf)
    best = air.argmin(0)
    return np.where(base[:, 0] == air[best, ids], original, best)


def main():
    duty = json.loads((ROOT / "e1161/locked.json").read_text())["H"]["partial"]
    assert duty == 0.9724473257698553
    archive, rows = {}, []
    with np.load(ROOT / "e1189/paths.npz") as reference:
        for group, period in [(3, "early"), (4, "late")]:
            days = reference[period + "_days"]
            histories, outcomes, neutral = [], [], []
            for j, fit in enumerate(FITS):
                with (np.load(ROOT / f"e1156/run_{group}_{fit}.npz") as lib,
                      np.load(ROOT / f"e1157/run_{group}_{fit}.npz") as f):
                    assert lib["digest"] == f["digest"]
                    np.testing.assert_array_equal(lib["day"], f["day"])
                    keep = np.isin(lib["day"], days)
                    np.testing.assert_array_equal(lib["day"][keep], days)
                    ids = np.flatnonzero(np.repeat(keep, 5))
                    values = lib["library"][:, ids]
                    original = f["real"][0, 0, ids]
                decisions = np.stack([original, choose(values, original, True), choose(values, original, False)])
                metrics = values[decisions, np.arange(len(ids))].reshape(3, len(days), 5, 4)
                base = values[0].reshape(len(days), 5, 4)
                np.testing.assert_allclose(base.mean(1), reference[period + "_paths"][j, 0])
                np.testing.assert_allclose(metrics[0].mean(1), reference[period + "_paths"][j, 1])
                histories.append(decisions.reshape(3, len(days), 5))
                outcomes.append(metrics)
                neutral.append(base)
            modes = np.stack(histories)
            daily = np.mean(outcomes, axis=(0, 3))
            baseline = np.mean(neutral, axis=(0, 2))
            archive[period + "_days"] = days
            archive[period + "_schedules"] = modes
            archive[period + "_daily"] = daily
            archive[period + "_neutral"] = baseline
            w = stats.weights(days)
            for i, name in enumerate(MODES):
                curve = duty * (w @ (daily[i] - daily[0]))
                curve[:, 0] *= -100 / (w @ baseline[:, 0])
                changed = (modes[:, i] != modes[:, 0]).mean()
                for k, metric in enumerate(METRICS):
                    low, high = np.percentile(curve[1:, k], [2.5, 97.5])
                    rows.append([period, name, metric, curve[0, k], low, high, changed])
    table = pd.DataFrame(rows, columns=["period", "mode", "metric", "point", "lo", "hi", "changed_fraction_active"])
    primary = table[(table["mode"] == "quality") & (table.metric == METRICS[0])]
    assert len(primary) == 2
    verdict = {"duty": duty, "periods_reaching_one_pp": int((primary.point >= 1).sum()),
               "both_reach_one_pp": bool((primary.point >= 1).all())}
    TABLES.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "exchange.npz", **archive)
    table.to_csv(TABLES / "summary.csv", index=False)
    (TABLES / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
    print(table.to_string(index=False))
    print(verdict)


if __name__ == "__main__":
    main()
