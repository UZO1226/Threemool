"""Compare equally calibrated F, H and N at common air budgets."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from recal import HERE,OUT,ROOT,ARMS
sys.path.insert(0,str(HERE.parent/"e1166"))
from review_fixed import summarize,stats,METRICS
TABLES=Path(os.getenv("E1167_TABLES",HERE))


def main():
    raw=[]; neutral=[]
    for fit in range(113101,113109):
        with np.load(ROOT/f"e1166/fit_{fit}.npz") as old,np.load(OUT/f"fit_{fit}.npz") as new:
            np.testing.assert_array_equal(old["day"],new["day"])
            np.testing.assert_array_equal(old["neutral"][1],new["neutral"])
            if raw:np.testing.assert_array_equal(days,new["day"])
            days=new["day"]
            raw.append(np.stack([old["metrics"][1],new["metrics"]]).reshape(2,3,9,27,5,4).mean(4))
            neutral.append(new["neutral"].reshape(27,5,4).mean(1))
    base=np.stack([np.mean(neutral,axis=0)]*2)
    val=summarize(np.mean(raw,axis=0),base,days)
    rows=[]; coverage=[]
    for budget in (.9,1.):
        points={}
        for t,mode in enumerate(("old","new")):
            for i,arm in enumerate(ARMS):
                curve=val[:,t,i]
                point=stats.crossing(curve,budget)
                points[mode+"_"+arm]=point
                coverage.append([budget,mode,arm,bool(np.isfinite(point[0,0])),
                                 int(np.isfinite(point[1:,0]).sum()),int(np.sum(curve[1:,0,0]>=budget))])
            for a,b in [("F","N"),("H","N"),("F","H")]:
                points[f"{mode}_{a}-{b}"]=points[mode+"_"+a]-points[mode+"_"+b]
        for key in ("F","H","N","F-N","H-N","F-H"):
            points["change_"+key]=points["new_"+key]-points["old_"+key]
        for name,v in points.items():
            for k,key in enumerate(METRICS[1:],1):
                rows.append([budget,name,key,*stats.summary(v[:,k])])
        if budget==.9:
            def classify(name):
                x=points[name][:,1]
                if not np.isfinite(x).all():return "insufficient_support"
                lo,hi=np.quantile(x[1:],[.025,.975])
                return "lower" if hi<0 else "higher" if lo>0 else "unresolved"
            verdict=dict(change_in_F_minus_N=classify("change_F-N"),recalibrated_F_minus_N=classify("new_F-N"))
    TABLES.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows,columns=["budget","contrast","metric","point","lo","hi","draws"]).to_csv(TABLES/"matched.csv",index=False)
    pd.DataFrame(coverage,columns=["budget","calibration","arm","point_reached","draws","neutral_draws"]).to_csv(TABLES/"support.csv",index=False)
    (TABLES/"verdict.json").write_text(json.dumps(verdict,indent=2)+"\n")


if __name__=="__main__":
    main()
