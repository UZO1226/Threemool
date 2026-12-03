"""Change only the initial calibration sample for the frozen e1141 policies."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1141"))
import transfer as base

OUT = Path(os.getenv("E1142_TABLES", HERE))
ROOT = base.prev.ROOT
FITS = base.prev.replay.prev.SEEDS
STATS = base.prev.stats
EDGES = (("original4", "refits5"), ("original4", "original5"),
         ("original4", "refits4"), ("refits4", "refits5"), ("original5", "refits5"))
FIELDS = ["point", "lo", "hi", "valid"]


def training_air(fit):
    days, policies = base.prev.read("train", fit)
    path = ROOT / (f"e1139/train_{fit}.npz" if fit else "e1141/uniform.npz")
    with np.load(path) as data:
        np.testing.assert_array_equal(days, data["day"])
        if fit:
            keep = data["arm"] == "U"
            np.testing.assert_array_equal(data["setting"][keep], base.prev.replay.DEPTH)
        else:
            keep = slice(None)
            np.testing.assert_array_equal(data["depth"], base.prev.replay.DEPTH)
        uniform = data["trace"][keep, ..., 0].sum(-1).reshape(7, len(days), 5) * .25
    return days, np.concatenate((policies[..., 0], uniform))


def calibrate():
    days, original = training_air(0)
    refits = []
    for fit in FITS:
        dates, air = training_air(fit)
        np.testing.assert_array_equal(dates, days)
        refits.append(air)
    rows = []
    for group, air in (("original", original), ("refits", np.mean(refits, axis=0))):
        for size in (4, 5):
            totals = air[:, :, :size].mean((1, 2))
            savings = 100 * (1 - totals / totals[0])
            for budget in base.BUDGETS:
                for arm in base.NAMES:
                    ids = np.flatnonzero((base.ARMS == "B") | (base.ARMS == arm))
                    hits = np.flatnonzero(savings[ids] >= budget)
                    low = high = probability = 0.
                    if hits.size:
                        left, right = ids[hits[0]-1:hits[0]+1]
                        low, high = base.SETTINGS[[left, right]]
                        probability = (budget-savings[left])/(savings[right]-savings[left])
                    rows.append([f"{group}{size}", budget, arm, bool(hits.size), low, high, probability])
    locks = pd.DataFrame(rows, columns=["source", "budget", "arm", "available", "low", "high", "prob_high"])
    ref = pd.read_csv(HERE.parent / "e1141/mixtures.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(locks.iloc[:8, 1:].reset_index(drop=True), ref, check_dtype=False, atol=1e-11, rtol=0)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "mixtures.csv"
    data = locks.to_csv(index=False)
    if path.exists() and data != path.read_text():
        raise ValueError("Calibration differs from stored lock")
    if not path.exists():
        path.write_text(data)
    print(locks.groupby("source").available.sum())


def evaluate():
    locks = pd.read_csv(OUT / "mixtures.csv", float_precision="round_trip")
    operating, gaps, reductions, joint = [], [], [], []
    for period in ("held", "dev_raw"):
        panels = []
        for fit in FITS:
            dates, panel = base.panel_for(period, fit)
            if panels:
                np.testing.assert_array_equal(dates, days)
            days = dates
            panels.append(panel)
        weights = STATS.weights(days)
        panel = np.mean(panels, axis=0)
        neutral = weights @ panel[0]
        errors = {}
        for (source, budget), group in locks.groupby(["source", "budget"]):
            changes = {}
            for row in group.itertuples():
                diff = np.full_like(neutral, np.nan)
                if row.available:
                    a, b = base.index(row.arm, row.low), base.index(row.arm, row.high)
                    mix = (1-row.prob_high)*panel[a] + row.prob_high*panel[b]
                    diff = weights @ mix - neutral
                    diff[:, 0] *= -100/neutral[:, 0]
                changes[row.arm] = diff
                for i, metric in enumerate(STATS.METRICS):
                    operating.append([period, source, budget, row.arm, metric, *STATS.summary(diff[:, i])])
                error = diff[:, 0] - budget
                errors[source, budget, row.arm] = error
                gaps.append([period, source, budget, row.arm, *STATS.summary(error)])
            f = changes["F"]
            feasible = f[0, 0] >= budget and np.all(f[0, 1:] <= STATS.LIMIT)
            passed = bool(feasible)
            for ref in ("H", "N"):
                other = changes[ref]
                gain = STATS.summary(other[:, 1]-f[:, 1])
                passed &= bool(f[0, 0] >= other[0, 0] and np.all(f[0, 2:] <= other[0, 2:]) and gain[1] > 0 and gain[3] == 399)
            joint.append(dict(period=period, source=source, budget=budget, operating=bool(feasible), passes=passed))
        for left, right in EDGES:
            for budget in base.BUDGETS:
                for arm in base.NAMES:
                    gain = abs(errors[left, budget, arm]) - abs(errors[right, budget, arm])
                    reductions.append([period, left, right, budget, arm, *STATS.summary(gain)])
    keys = ["period", "source", "budget", "arm"]
    def save(name, entries, columns):
        frame = pd.DataFrame(entries, columns=columns+FIELDS)
        frame.to_csv(OUT / f"{name}.csv", index=False)
        return frame
    save("operating", operating, keys+["metric"])
    error = save("target_gap", gaps, keys)
    save("error_reduction", reductions, ["period", "before", "after", "budget", "arm"])
    primary = error.query("source=='refits5' and budget==1 and arm=='F'")
    assert len(primary) == 2
    complete = primary.point.notna().all() and primary.valid.eq(399).all()
    def classify(far, near):
        if not complete:
            return "unavailable"
        if far.all():
            return "persistent"
        return "close" if near.all() else "mixed"
    verdict = dict(point=classify(primary.point.abs() > .5, primary.point.abs() <= .2),
                   interval=classify((primary.lo > .5) | (primary.hi < -.5),
                                     (primary.lo >= -.2) & (primary.hi <= .2)), joint=joint)
    (OUT / "verdict.json").write_text(json.dumps(verdict, indent=2)+"\n")
    print(primary.to_string(index=False), verdict["point"], verdict["interval"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["calibrate", "evaluate"])
    phase = parser.parse_args().phase
    if phase == "calibrate":
        calibrate()
    else:
        evaluate()
