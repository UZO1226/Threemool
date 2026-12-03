"""Verify clocks from raw records, compute regressions via centering, and resample dates."""
import csv
import json
import sys
from importlib.util import module_from_spec, spec_from_file_location

import numpy as np
import pandas as pd
from nitrate import ARMS, HERE, ROOT, OUT, TABLES, support

sys.path.insert(0, str(HERE.parent/"e1161"))
spec = spec_from_file_location("audit",HERE.parent/"e1161/verify.py")
audit = module_from_spec(spec)
spec.loader.exec_module(audit)


def main():
    table = pd.read_csv(TABLES/"summary.csv").set_index(["period","arm","metric"])
    verdict = json.loads((TABLES/"verdict.json").read_text())
    with np.load(OUT/"predictions.npz") as arc:
        days, truth, sim, predicted = (arc[key] for key in ("days","truth","sim","pred"))
    splits = json.loads((HERE.parent/"e30/data_manifest.json").read_text())["splits"]
    excluded = set(splits["val"]+splits["test"])
    excluded.update(d for i,d in enumerate(splits["train"]) if i//7 in (3,7,11,15,19,23))
    assert len(set(days))==41 and not set(days) & excluded and days[20]<days[21]
    keys = {(d,t) for d in days for t in ("13:42:00","15:12:00")}
    records = {}
    with support.SOURCE.open() as f:
        for row in csv.DictReader(f,delimiter="\t"):
            d,t = row["DATETIME"].split()
            if d>days[-1]:
                break
            if (d,t) in keys:
                assert (d,t) not in records
                records[d,t] = [float(row["NH4"]), float(row["NO3"])]
    assert len(records)==82
    raw = np.array([[records[d,t] for t in ("13:42:00","15:12:00")] for d in days])
    np.testing.assert_allclose(truth,raw,rtol=1e-6,atol=1e-6)
    for part,stage in [(range(21),"held"),(range(21,41),"dev_raw")]:
        totals = np.zeros((len(part),2,2))
        for fit in range(113101,113109):
            with np.load(ROOT/f"e1170/{stage}_{fit}.npz") as z:
                cube = z["full"]
                for j,i in enumerate(part):
                    idx = list(z["day"]).index(days[i])
                    for step,minutes in enumerate((90,180)):
                        totals[j,step] += cube[idx,:,minutes//15-1,:2].sum(0,dtype=float)
        np.testing.assert_allclose(totals/40,sim[part],atol=1e-10)
    x = (raw-sim)[:,0]
    y = (raw-sim)[:,1,0]
    preds = [sim[:,1,0],raw[:,0,0]]
    for k,name in enumerate(ARMS[2:]):
        train = x[:21,:k]
        centered = train-train.mean(0)
        slopes = np.linalg.solve(centered.T@centered,centered.T@(y[:21]-y[:21].mean())) if k else np.array([])
        intercept = y[:21].mean()-train.mean(0)@slopes
        np.testing.assert_allclose([intercept,*slopes],verdict["locked_beta"][name],atol=2e-6)
        preds.append(np.maximum(0,sim[:,1,0]+intercept+x[:,:k]@slopes))
    np.testing.assert_allclose(np.array(preds).T,predicted,atol=3e-6)
    errors = np.array(preds).T - raw[:,1,0,None]
    passes = {}
    for period,sl in [("early_fit",slice(0,21)),("late_eval",slice(21,None))]:
        mae,bias=[],[]
        for count in audit.bootstrap_days(days[sl].astype("datetime64[D]")):
            sample=np.repeat(errors[sl], count.astype(int),axis=0)
            mae.append(abs(sample).mean(0))
            bias.append(sample.mean(0))
        for j,arm in enumerate(ARMS):
            vals=dict(mae=np.array(mae)[:,j],bias=np.array(bias)[:,j])
            if j<4:
                vals["mae_minus_joint"] = vals["mae"]-np.array(mae)[:,-1]
            for stat,v in vals.items():
                expected=[v[0],*np.percentile(v[1:],[2.5,97.5])]
                np.testing.assert_allclose(expected,table.loc[(period,arm,stat)].to_numpy(),atol=3e-6)
                if period=="late_eval" and arm in ("raw","nh4") and stat=="mae_minus_joint":
                    passes[arm]=bool(expected[1]>0)
    assert passes==verdict["checks"] and all(passes.values())==verdict["passed"]
    print("Verified 82 CSV timestamps, 40 model paths per date, calibration coefficients, 28 summary rows and the held-forward decision.")


if __name__=="__main__":
    main()
