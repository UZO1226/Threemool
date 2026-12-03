"""Report date-paired estimates and validate effects by subset coefficients."""
from itertools import combinations
import importlib.util
import json
from math import factorial
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=Path(os.environ.get("E1177_OUT","/home/jio/fcsrl_src/results/e1177"))
TABLES=Path(os.environ.get("E1177_TABLES",HERE))
spec=importlib.util.spec_from_file_location("calendar_stats",HERE.parent/"e1121/report.py")
stats=importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)


def main():
    panels=[]
    for fit in range(113101,113109):
        with np.load(OUT/f"fit_{fit}.npz") as z:
            flow=z["flow"]
            parts=z["parts"]
            if panels:
                np.testing.assert_array_equal(days,z["day"])
            days=z["day"]
            for j in range(3):
                other=[k for k in range(3) if k!=j]
                check=np.zeros_like(parts[:,j])
                for size in range(3):
                    weight=factorial(size)*factorial(2-size)/6
                    for subset in combinations(other,size):
                        mask=sum(1<<k for k in subset)
                        check+=weight*(flow[:,mask|(1<<j)]-flow[:,mask])
                np.testing.assert_allclose(check,parts[:,j],atol=1e-8)
            total=flow[:,-1]-flow[:,0]
            per=np.stack([flow[:,0],flow[:,-1],total,*parts.transpose(1,0,2,3,4),
                          parts[:,0]-parts[:,1]-parts[:,2]],axis=1)
            panels.append(per.mean((3,4)))
    daily=np.mean(panels,axis=0)
    w=stats.weights(days)
    rows=[]
    for i,leg in enumerate(("B_to_A","B_to_R","R_to_A")):
        for j,term in enumerate(("from","to","gap","NH4","NO3","DO","NH4_minus_others")):
            rows.append([leg,term,*stats.summary(w@daily[i,j])])
    report=pd.DataFrame(rows,columns=["leg","term","point","lo","hi","draws"])
    main=report[report.leg=="B_to_A"].set_index("term")
    gap=main.loc["gap","point"]
    contrast=main.loc["NH4_minus_others"]
    decision="unresolved"
    if gap>0 and contrast.lo>0:
        decision="NH4_majority"
    elif gap>0 and contrast.hi<0:
        decision="other_groups_majority"
    TABLES.mkdir(parents=True,exist_ok=True)
    report.to_csv(TABLES/"summary.csv",index=False)
    (TABLES/"verdict.json").write_text(json.dumps({"primary":decision},indent=2)+"\n")
    print("Subset-coefficient verification passed for all eight fits.")


if __name__=="__main__":
    main()
