"""Compare schedule selection on donor worlds with outcomes on the excluded world."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1190"))
from exchange import FITS, METRICS, ROOT, choose, stats

OUT = Path(os.environ.get("E1191_OUT", ROOT / "e1191"))
TABLES = Path(os.environ.get("E1191_TABLES", HERE))
MODES = ("original", "self", "other_members", "other_fits")


def libraries(group, days):
    data, anchors = [], []
    for fit in FITS:
        with (np.load(ROOT / f"e1156/run_{group}_{fit}.npz") as lib,
              np.load(ROOT / f"e1157/run_{group}_{fit}.npz") as code):
            assert lib["digest"] == code["digest"]
            np.testing.assert_array_equal(lib["day"], code["day"])
            mask = np.isin(lib["day"], days)
            np.testing.assert_array_equal(days, lib["day"][mask])
            keep = np.flatnonzero(mask.repeat(5))
            data.append(lib["library"][:, keep].reshape(64, len(days), 5, 4).transpose(2, 0, 1, 3))
            anchors.append(code["real"][0, 0, keep].reshape(len(days), 5).T)
    return np.array(data), np.array(anchors)


def main():
    lock = json.loads((ROOT / "e1161/locked.json").read_text())
    duty = min(lock[a]["partial"] for a in ("F", "H"))
    archive, rows = {}, []
    with np.load(ROOT / "e1190/exchange.npz") as ref:
        for group, period in [(3, "early"), (4, "late")]:
            days = ref[period + "_days"]
            data, anchors = libraries(group, days)
            n = len(days)
            schedules = np.empty((8, 5, 4, n), dtype=int)
            values = np.empty((8, 5, 4, n, 4))
            for fit in range(8):
                external = data[np.arange(8) != fit].mean((0, 1))
                for member in range(5):
                    target = data[fit, member]
                    base = anchors[fit, member]
                    siblings = data[fit, np.arange(5) != member].mean(0)
                    picks = [base, choose(target, base, True), choose(siblings, base, True),
                             choose(external, base, True)]
                    schedules[fit, member] = picks
                    values[fit, member] = target[np.asarray(picks), np.arange(n)]
            np.testing.assert_array_equal(schedules[:, :, :2].transpose(0, 2, 3, 1),
                                          ref[period + "_schedules"][:, :2])
            delta = values - values[:, :, :1]
            neutral = data[:, :, 0, :, 0].mean((0, 1))
            w = stats.weights(days)
            for i, mode in enumerate(MODES):
                diff = delta[:, :, i]
                curves = duty * (w @ diff.mean((0, 1)))
                curves[:, 0] *= -100 / (w @ neutral)
                changed = np.mean(schedules[:, :, i] != anchors)
                violation = np.mean(np.any(diff[..., 1:] > 1e-10, axis=-1))
                for k, metric in enumerate(METRICS):
                    lo, hi = np.percentile(curves[1:, k], [2.5, 97.5])
                    rows.append([period, mode, metric, curves[0, k], lo, hi, changed, violation])
            archive[period + "_days"] = days
            archive[period + "_schedules"] = schedules
            archive[period + "_delta"] = delta
            archive[period + "_neutral"] = neutral
    table = pd.DataFrame(rows, columns=["period", "mode", "metric", "point", "lo", "hi",
                                        "active_changed", "active_any_quality_increase"])
    primary = table[table["mode"] == "other_fits"].pivot(index="period", columns="metric", values="point")
    passed = (primary[METRICS[0]] >= 1) & (primary[list(METRICS[1:])] <= 1e-10).all(axis=1)
    verdict = dict(periods_passed=int(passed.sum()), both_pass=bool(passed.all()), duty=duty)
    OUT.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "transfer.npz", **archive)
    table.to_csv(TABLES / "summary.csv", index=False)
    (TABLES / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
    print(table.to_string(index=False))
    print(verdict)


if __name__ == "__main__":
    main()
