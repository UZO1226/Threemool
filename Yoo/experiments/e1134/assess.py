"""Pair equal-air estimates by actual calendar dates; keep unsupported draws missing."""
import importlib.util
import json
import os

import numpy as np
import pandas as pd
from lookahead import HERE, ROOT, OUT, QS, previous

spec = importlib.util.spec_from_file_location("allocation_report", HERE.parent/"e1121/report.py")
paired = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paired)
ARMS = ("N", "F", "local", "daily")
BUDGETS = (1., 1.5)


def evaluate():
    panels = []
    fits = []
    for fit in previous.prev.SEEDS:
        with np.load(ROOT/f"e1131/dev_{fit}.npz") as old, np.load(OUT/f"eval_{fit}.npz") as new:
            np.testing.assert_array_equal(new["day"], old["day"])
            np.testing.assert_array_equal(new["quantile"], QS)
            if panels:
                np.testing.assert_array_equal(dates, new["day"])
            dates = new["day"]
            parts = []
            for arm in ("B","N","F"):
                idx = old["arm"] == arm
                if arm != "B":
                    np.testing.assert_array_equal(old["q"][idx], QS)
                parts.append(old["metrics"][idx])
            np.testing.assert_array_equal(previous.REF.metrics(new["trace"]), new["metrics"])
            parts.append(new["metrics"])
            metrics = np.concatenate(parts).reshape(21,27,5,4).mean(axis=2)
            panels.append(metrics)
            for i, values in enumerate(metrics.mean(axis=1)):
                fits.append([fit,"B" if i==0 else ARMS[(i-1)//5],0 if i==0 else QS[(i-1)%5],*values])
    actual = np.einsum("bd,rdk->brk",paired.weights(dates),np.mean(panels,axis=0))
    change = actual - actual[:,:1]
    change[:,:,0] *= -100 / actual[:,0,0,None]
    op, comparisons, settings = [], [], []
    achieved = {}
    baseline = pd.read_csv(HERE.parent/"e1131/operating.csv").query("group=='new'").set_index(["arm","budget","metric"])
    for i, arm in enumerate(ARMS):
        curve = change[:,1+5*i:6+5*i]
        for qi,q in enumerate(QS):
            for j,metric in enumerate(paired.METRICS):
                settings.append([arm,q,metric,*paired.summary(curve[:,qi,j])])
        for b in BUDGETS:
            v = achieved[arm,b] = paired.crossing(curve,b)
            for j, metric in enumerate(paired.METRICS):
                record = paired.summary(v[:,j])
                op.append([arm,b,metric,*record])
                if arm in ("N","F"):
                    np.testing.assert_allclose(record,baseline.loc[(arm,b,metric),["point","lo","hi","valid"]].astype(float),atol=1e-10)
    outcome = {}
    for ref,arm in (("N","local"),("N","daily"),("daily","local")):
        stats = []
        for b in BUDGETS:
            gain = achieved[ref,b][:,1] - achieved[arm,b][:,1]
            summary = paired.summary(gain)
            comparisons.append([ref,arm,b,*summary])
            stats.append(summary)
        if not all(np.isfinite(p) and n == 399 for p,lo,hi,n in stats):
            label = "incomplete_support"
        elif all(lo > 0 for _,lo,_,_ in stats):
            label = "better"
        elif all(hi < 0 for _,_,hi,_ in stats):
            label = "worse"
        elif all(lo <= 0 <= hi for _,lo,hi,_ in stats):
            label = "unresolved"
        else:
            label = "mixed"
        outcome[f"{ref}_minus_{arm}"] = label
    if outcome["N_minus_local"] == "better":
        gains = [achieved["N",b][0,1]-achieved["local",b][0,1] for b in BUDGETS]
        outcome["small_at_both"] = all(bool(g < .2 * achieved["N",b][0,1]) for b,g in zip(BUDGETS,gains))
        outcome["F_fraction_point"] = [float((achieved["N",b][0,1]-achieved["F",b][0,1])/g) for b,g in zip(BUDGETS,gains)]
    folder = HERE if "E1134_TABLES" not in os.environ else type(HERE)(os.environ["E1134_TABLES"])
    folder.mkdir(exist_ok=True,parents=True)
    for filename,rows,cols in [
        ("operating",op,["arm","budget","metric"]),("contrasts",comparisons,["reference","arm","budget"]),
        ("settings",settings,["arm","quantile","metric"])
    ]:
        pd.DataFrame(rows,columns=cols+["point","lo","hi","valid"]).to_csv(folder/(filename+".csv"),index=False)
    pd.DataFrame(fits,columns=["fit","arm","quantile","air_m3","mean_nh","nh_minutes","do_minutes"]).to_csv(folder/"fits.csv",index=False)
    (folder/"verdict.json").write_text(json.dumps(outcome,indent=2)+"\n")
    print(outcome,flush=True)


if __name__ == "__main__":
    evaluate()
