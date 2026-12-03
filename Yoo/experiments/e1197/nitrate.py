"""Test a fixed two-sensor correction against one-sensor and uncorrected forecasts."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e1182"))
import support

ROOT = support.ROOT
TABLES = Path(os.environ.get("E1197_TABLES", HERE))
OUT = Path(os.environ.get("E1197_OUT", ROOT/"e1197"))
ARMS = ("raw", "persist", "constant", "nh4", "nh4_no3")


def panel(days, stage):
    members = []
    for fit in range(113101, 113109):
        with np.load(ROOT/f"e1170/{stage}_{fit}.npz") as z:
            mask = np.isin(z["day"], days)
            np.testing.assert_array_equal(z["day"][mask], days)
            actual = z["truth"][mask][:,[54,60],:2]
            if members:
                np.testing.assert_array_equal(truth, actual)
            truth = actual
            members.append(z["full"][mask][:,:,[5,11],:2].astype(float))
    return truth, np.mean(members, axis=(0,2))


def main():
    with np.load(ROOT/"e1196/observed.npz") as ref:
        days = ref["days"]
    early = 21
    assert len(days) == 41 and (days[1:]>days[:-1]).all()
    parts = [panel(days[:early],"held"), panel(days[early:],"dev_raw")]
    truth, sim = (np.concatenate(items) for items in zip(*parts))
    error = truth - sim
    design = np.column_stack([np.ones(len(days)), error[:,0]])
    target = error[:,1,0]
    estimates = [sim[:,1,0], truth[:,0,0]]
    coefs = {}
    for width, name in enumerate(ARMS[2:],1):
        x = design[:,:width]
        beta, _, rank, _ = np.linalg.lstsq(x[:early],target[:early],rcond=None)
        if rank != width:
            raise ValueError(f"Singular calibration for {name}")
        coefs[name] = beta.tolist()
        estimates.append(np.maximum(0,sim[:,1,0] + x@beta))
    pred = np.column_stack(estimates)
    residual = pred-truth[:,1,0,None]
    rows = []
    passed = {}
    for label, sl in [("early_fit",slice(0,early)),("late_eval",slice(early,None))]:
        w = support.stats.weights(days[sl])
        mae = w @ abs(residual[sl])
        bias = w @ residual[sl]
        for j,arm in enumerate(ARMS):
            pairs = [("mae",mae[:,j]),("bias",bias[:,j])]
            if arm != ARMS[-1]:
                pairs.append(("mae_minus_joint",mae[:,j]-mae[:,-1]))
            for metric, values in pairs:
                lo,hi = np.quantile(values[1:],[.025,.975])
                rows.append([label,arm,metric,values[0],lo,hi])
                if label=="late_eval" and metric=="mae_minus_joint" and arm in ("raw","nh4"):
                    passed[arm] = bool(lo>0)
    table = pd.DataFrame(rows,columns=["period","arm","metric","point","lo","hi"])
    result = dict(locked_beta=coefs,checks=passed,passed=all(passed.values()))
    OUT.mkdir(parents=True,exist_ok=True)
    TABLES.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(OUT/"predictions.npz",days=days,truth=truth,sim=sim,pred=pred)
    table.to_csv(TABLES/"summary.csv",index=False)
    (TABLES/"verdict.json").write_text(json.dumps(result,indent=2)+"\n")
    print(table.round(5).to_string(index=False))
    print(result)


if __name__ == "__main__":
    main()
