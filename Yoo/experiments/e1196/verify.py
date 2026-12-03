"""Reconstruct measured intervals and rank repeated calendar days using integer copies."""
import csv
import json
from importlib.util import module_from_spec, spec_from_file_location
import sys
import numpy as np
import pandas as pd
from selection import HERE, METRICS, OUT, TABLES, support

sys.path.insert(0, str(HERE.parent / "e1161"))
spec = spec_from_file_location("audit", HERE.parent / "e1161/verify.py")
audit = module_from_spec(spec)
spec.loader.exec_module(audit)


def independent(scores, selected, labels, ids):
    f = selected[ids]
    count = f.sum()
    if not count:
        return np.full((3,3),np.nan)
    values = []
    for a in range(3):
        flags = f.astype(float)
        if a:
            for j, needed in enumerate(f.sum(0)):
                s = scores[a, ids, j]
                flags[:,j] = 0
                if needed:
                    cutoff = sorted(s)[needed-1]
                    flags[s < cutoff,j] = 1
                    flags[s == cutoff,j] = (needed-(s<cutoff).sum())/(s==cutoff).sum()
        assert np.allclose(flags.sum(0), f.sum(0))
        risk = (flags[...,None]*labels[ids]).sum((0,1))/count
        values.append([*risk, 1-np.minimum(flags,f).sum()/count])
    return np.array(values)


def main():
    result = json.loads((TABLES/"verdict.json").read_text())
    table = pd.read_csv(TABLES/"summary.csv").set_index(["period","arm","metric"])
    with np.load(OUT/"observed.npz") as z:
        days, steps, scores, chosen, labels = [z[k] for k in ("days","steps","scores","chosen","minutes")]
    manifest = json.loads((HERE.parent/"e30/data_manifest.json").read_text())["splits"]
    excluded = set(manifest["val"]+manifest["test"])
    excluded.update(d for i,d in enumerate(manifest["train"]) if i//7 in (3,7,11,15,19,23))
    assert len(set(days)) == 41 and not set(days) & excluded
    with np.load(support.ROOT/"e1183/decisions.npz") as z, np.load(support.ROOT/"e1121/cutoffs.npz") as q:
        np.testing.assert_array_equal(scores,z["scores"][:,list(z["sources"]).index("last")])
        np.testing.assert_array_equal(chosen,scores[0]<=q["feasibility"][0])
    raw = {d:{} for d in days}
    with support.SOURCE.open() as f:
        for row in csv.DictReader(f,delimiter="\t"):
            d, t = row["DATETIME"].split()
            if d > days[-1]:
                break
            if d in raw:
                assert t not in raw[d]
                raw[d][t] = [float(row["NH4"])>4, any(float(row[f"DO_{k}"])>2 for k in (1,2,3))]
    for i,d in enumerate(days):
        for j,start in enumerate(steps):
            span = [12+15*t for t in range(start+1,start+13)]
            values = [raw[d][f"{m//60:02d}:{m%60:02d}:00"] for m in span]
            np.testing.assert_array_equal(15*np.sum(values,axis=0),labels[i,j])
    for part, sl in [("early",slice(0,21)),("late",slice(21,None))]:
        ids = np.arange(len(days))[sl]
        rep = [independent(scores,chosen,labels,np.repeat(ids,w.astype(int)))
               for w in audit.bootstrap_days(days[sl].astype("datetime64[D]"))]
        arr = np.array(rep)
        valid = np.isfinite(arr[1:,0,0])
        arr = np.concatenate([arr, arr[:,0:1]-arr[:,1:]],axis=1)
        bounds = np.percentile(arr[1:][valid],[2.5,97.5],axis=0)
        for j,name in enumerate(("F","H","N","F-H","F-N")):
            for k,metric in enumerate((*METRICS,"different_fraction")):
                if j>=3 and k==2:
                    continue
                row = table.loc[part,name,metric]
                np.testing.assert_allclose(row[["point","lo","hi"]], [arr[0,j,k],*bounds[:,j,k]],atol=1e-10)
                assert row.valid==valid.sum()
        assert result[part]["selected"]==chosen[sl].sum()
        expected = bool((bounds[1,3:,:2]<0).all()) if valid.all() else None
        assert result[part]["passed"]==expected
    print("Verified 246 timestamp windows, 492 measured labels, 26 summary rows, two verdicts and coverage by clock in all resamples.")


if __name__ == "__main__":
    main()
