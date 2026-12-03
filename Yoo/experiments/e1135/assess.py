"""Pair matched-air curves by calendar date at fixed process fits."""
import json
import os
from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd

from masked import base, HERE, ROOT, OUT, QS, MODES

spec=importlib.util.spec_from_file_location("e1121_report",HERE.parent/"e1121/report.py")
stats=importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)
TABLES=Path(os.getenv("E1135_TABLES",HERE))
ARMS=("N",*MODES)
BUDGETS=(1.,1.5)


def assess():
    panels=[]
    for fit in base.previous.prev.SEEDS:
        with np.load(OUT/f"eval_{fit}.npz") as z,np.load(ROOT/f"e1131/dev_{fit}.npz") as ref:
            days=ref["day"]
            np.testing.assert_array_equal(days,z["day"])
            np.testing.assert_array_equal(z["modes"],MODES)
            np.testing.assert_array_equal(z["quantiles"],QS)
            source=z["trace"].reshape(20,135,95,3)
            selected=ref["metrics"][np.isin(ref["arm"],["B","N"])]
            value=np.concatenate((selected,base.REF.metrics(source))).reshape(26,27,5,4)
            panels.append(value.mean(axis=2))
    calendar=stats.weights(days)
    values=np.einsum("bd,rdk->brk",calendar,np.mean(panels,axis=0))
    change=values-values[:,:1]
    change[:,:,0]*=-100/values[:,0,0,None]
    matches={}; operating=[]; comparisons=[]; retained=[]; settings=[]
    old=pd.read_csv(HERE.parent/"e1134/operating.csv").set_index(["arm","budget","metric"])
    for i,arm in enumerate(ARMS):
        curve=change[:,1+5*i:6+5*i]
        for j,q in enumerate(QS):
            settings.append([arm,q,*curve[0,j]])
        for b in BUDGETS:
            x=matches[arm,b]=stats.crossing(curve,b)
            for j,name in enumerate(stats.METRICS):
                result=stats.summary(x[:,j])
                operating.append([arm,b,name,*result])
                if arm in ("N","full"):
                    label="daily" if arm=="full" else arm
                    np.testing.assert_allclose(result,old.loc[label,b,name][["point","lo","hi","valid"]],atol=1e-9)
    verdict={}
    for arm in MODES:
        records=[]
        for b in BUDGETS:
            x=matches[arm,b][:,1]
            gain=matches["N",b][:,1]-x
            records.append(stats.summary(gain))
            comparisons.append(["N",arm,b,*records[-1]])
            if arm!="full":
                # Positive masked-minus-full = larger concentration burden under masking.
                for ref in (("full","share") if arm!="share" else ("full",)):
                    comparisons.append([arm,ref,b,*stats.summary(x-matches[ref,b][:,1])])
                gain_full=matches["N",b][0,1]-matches["full",b][0,1]
                retained.append([arm,b,gain[0]/gain_full if gain_full>0 else np.nan])
        if any(n!=399 or not np.isfinite(p) for p,lo,hi,n in records):
            status="incomplete"
        elif all(lo>0 for _,lo,_,_ in records):
            status="better"
        elif all(hi<0 for _,_,hi,_ in records):
            status="worse"
        elif all(lo<=0<=hi for _,lo,hi,_ in records):
            status="unresolved"
        else:
            status="mixed"
        verdict[arm]=status
    TABLES.mkdir(parents=True,exist_ok=True)
    cols=["point","lo","hi","valid"]
    for name,rows,labels in [("operating",operating,["arm","budget","metric",*cols]),
                             ("contrasts",comparisons,["left","right","budget",*cols]),
                             ("retained",retained,["arm","budget","fraction"]),
                             ("settings",settings,["arm","q",*stats.METRICS])]:
        pd.DataFrame(rows,columns=labels).to_csv(TABLES/(name+".csv"),index=False)
    (TABLES/"verdict.json").write_text(json.dumps(verdict,indent=2)+"\n")
    print(verdict,flush=True)


if __name__=="__main__":
    assess()
