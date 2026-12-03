"""Daily paired comparisons of delivered volume and total airflow variation."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1160"))
from transfer import ROOT, stats

OUT = Path(os.environ.get("E1194_OUT", ROOT / "e1194"))
TABLES = Path(os.environ.get("E1194_TABLES", HERE))
NAMES = ("air_saving_pct", "movement_minus_B", "movement_minus_equal_volume",
         "boundary_excess", "interior_excess", "movement", "neutral_movement")


def daily_measures(flow, duty):
    # Three arms by date by member by step.
    volume = .25 * flow.sum(-1)
    base = flow[0]
    assert (volume[0] > 0).all() and np.isfinite(flow).all()
    movement = np.abs(np.diff(flow, axis=-1))
    factor = volume / volume[0]
    equal = factor[..., None] * movement[0]
    excess = duty * (movement - equal)
    edge = np.isin(np.arange(1, 95), np.arange(12, 85, 12))
    tv = movement.sum(-1)
    measures = np.stack([duty*(volume[0] - volume), duty*(tv-tv[0]), excess.sum(-1),
                         excess[...,edge].sum(-1), excess[...,~edge].sum(-1),
                         duty*tv + (1-duty)*tv[0], np.broadcast_to(tv[0], tv.shape)], axis=-1)
    return volume, measures.mean(2)


def evaluate():
    lock = json.loads((ROOT / "e1161/locked.json").read_text())
    duty = min(lock[a]["partial"] for a in ("F","H"))
    rows, archive, passed = [], {}, []
    with np.load(ROOT / "e1189/paths.npz") as ref:
        for period, stage in (("early","held"),("late","dev_raw")):
            days = ref[period + "_days"]
            fit_stats, base_volumes = [], []
            for j, fit in enumerate(range(113101,113109)):
                with np.load(ROOT / f"e1139/{stage}_{fit}.npz") as z:
                    keep = np.isin(z["day"], days)
                    np.testing.assert_array_equal(z["day"][keep], days)
                    ids = [np.flatnonzero((z["arm"]==arm) & (z["setting"]==q)).item()
                           for arm,q in (("B",0),("F",20),("H",20))]
                    flow = z["trace"][ids][...,0][:,keep.repeat(5),:].reshape(3,len(days),5,95)
                volumes, measures = daily_measures(flow, duty)
                np.testing.assert_allclose(volumes.mean(2), ref[period + "_paths"][j,:,:,0], atol=1e-8)
                fit_stats.append(measures)
                base_volumes.append(volumes[0].mean(1))
            values = np.mean(fit_stats, axis=0)
            w = stats.weights(days)
            base = np.mean(base_volumes, axis=0)
            archive[period + "_days"] = days
            archive[period + "_measures"] = np.stack(fit_stats)
            archive[period + "_base_volume"] = np.stack(base_volumes)
            for arm, daily in (("F",values[1]),("H",values[2]),("F-H",values[1]-values[2])):
                curve = w @ daily
                curve[:,0] *= 100/(w @ base)
                low, high = np.percentile(curve[1:], [2.5,97.5], axis=0)
                for k, metric in enumerate(NAMES):
                    rows.append([period,arm,metric,curve[0,k],low[k],high[k]])
                if arm == "F":
                    passed.append(bool(low[0]>0 and low[1]>0))
    OUT.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "movement.npz", **archive)
    table = pd.DataFrame(rows,columns=["period","arm","metric","point","lo","hi"])
    table.to_csv(TABLES / "summary.csv",index=False)
    verdict = dict(duty=duty, periods_passed=sum(passed), both_pass=all(passed))
    (TABLES / "verdict.json").write_text(json.dumps(verdict,indent=2)+"\n")
    print(table[table.arm=="F"].to_string(index=False))
    print(verdict)


if __name__ == "__main__":
    evaluate()
