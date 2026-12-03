"""Rebuild each sum from consecutive delivered commands and physically rescaled reference paths."""
import json
from importlib.util import module_from_spec, spec_from_file_location
import sys

import numpy as np
import pandas as pd

from movement import HERE, NAMES, OUT, ROOT, TABLES
sys.path.insert(0, str(HERE.parent / "e1161"))
spec = spec_from_file_location("checks", HERE.parent / "e1161/verify.py")
checks = module_from_spec(spec)
spec.loader.exec_module(checks)


def main():
    splits = json.loads((HERE.parent / "e30/data_manifest.json").read_text())["splits"]
    excluded = set(splits["test"]+splits["val"])
    excluded.update(d for i,d in enumerate(splits["train"]) if i//7 in (3,7,11,15,19,23))
    p = json.loads((HERE.parent/"e1161/locked.json").read_text())["H"]["partial"]
    tab = pd.read_csv(TABLES/"summary.csv").set_index(["period","arm","metric"]).sort_index()
    success = []
    with np.load(OUT/"movement.npz") as saved:
        for period,stage in (("early","held"),("late","dev_raw")):
            dates = saved[period+"_days"]
            panels, bases = [], []
            for j, fit in enumerate(range(113101,113109)):
                with np.load(ROOT/f"e1139/{stage}_{fit}.npz") as z:
                    mask = np.array([d not in excluded for d in z["day"]])
                    np.testing.assert_array_equal(dates,z["day"][mask])
                    # e1139 raw layout: neutral row 0, F20 row 1, H20 row 6
                    np.testing.assert_array_equal(z["arm"][[0,1,6]], ["B","F","H"])
                    np.testing.assert_array_equal(z["setting"][[0,1,6]], [0,20,20])
                    data = z["trace"][[0,1,6]][...,0][:,mask.repeat(5),:]
                neutral = data[0]
                volume = neutral.sum(1)/4
                raw = []
                for flow in data:
                    scale = flow.sum(1)/neutral.sum(1)
                    match = scale[:,None] * neutral
                    np.testing.assert_allclose(match.sum(1),flow.sum(1))
                    diffs = [abs(x[:,1:] - x[:,:-1]) for x in (flow,neutral,match)]
                    actual,base,scaled = diffs
                    boundary = np.array([t in (12,24,36,48,60,72,84) for t in range(1,95)])
                    change = p*(actual-scaled)
                    tv = p*actual.sum(1)+(1-p)*base.sum(1)
                    vals = np.stack([p*(volume-flow.sum(1)/4), tv-base.sum(1), change.sum(1),
                                     change[:,boundary].sum(1),change[:,~boundary].sum(1),tv,base.sum(1)],1)
                    np.testing.assert_allclose(vals[:,2],vals[:,3]+vals[:,4],atol=1e-8)
                    raw.append(vals.reshape(len(dates),5,len(NAMES)).mean(1))
                np.testing.assert_allclose(raw,saved[period+"_measures"][j],atol=1e-8)
                panels.append(raw)
                bases.append(volume.reshape(len(dates),5).mean(1))
            panel,base = np.mean(panels,axis=0),np.mean(bases,axis=0)
            for arm,daily in (("F",panel[1]),("H",panel[2]),("F-H",panel[1]-panel[2])):
                curves = []
                for w in checks.bootstrap_days(dates.astype("datetime64[D]")):
                    row = np.average(daily,weights=w,axis=0)
                    row[0] *= 100/np.average(base,weights=w)
                    curves.append(row)
                lo,hi = np.percentile(curves[1:],[2.5,97.5],axis=0)
                np.testing.assert_allclose(tab.loc[(period,arm)].loc[list(NAMES)],
                                           np.stack([curves[0],lo,hi],1),atol=1e-8)
                if arm=="F":
                    success.append(bool(lo[0]>0 and lo[1]>0))
    verdict=json.loads((TABLES/"verdict.json").read_text())
    assert len(tab)==42 and verdict["periods_passed"]==sum(success) and verdict["both_pass"]==all(success)
    print("Verified 41 dates, 8 fits, 5 members, 94 increments per path, volume matching, 42 rows and verdict.")


if __name__ == "__main__":
    main()
