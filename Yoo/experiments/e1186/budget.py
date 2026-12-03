"""Nominal volume removable from a single frozen 3-hour window in the logged schedule."""
import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e1182"))
import support

ROOT=support.ROOT
OUT=Path(os.getenv("E1186_OUT",ROOT/"e1186"))
TABLES=Path(os.getenv("E1186_TABLES",HERE))
LABELS=("first_F","largest_F","largest_any")


def main():
    all_days,raw=support.read()
    days=all_days[63:]
    flow=raw[63:,:95,7]
    times=support.TIMES
    volume=flow.sum(axis=1)*.25
    windows=np.column_stack([flow[:,t:t+12].sum(1)*.25 for t in times])
    assert (flow>0).all() and (windows<=volume[:,None]).all()
    with np.load(ROOT/"e1183/decisions.npz") as z:
        np.testing.assert_array_equal(days,z["days"])
        np.testing.assert_array_equal(times,z["steps"])
        f=list(z["arms"]).index("feasibility")
        last=list(z["sources"]).index("last")
        allowed=z["cut"][f,last]
    first=allowed.argmax(axis=1)
    largest=np.where(allowed,windows,-np.inf).argmax(axis=1)
    choices=np.stack([np.where(allowed.any(1),first,-1),
                      np.where(allowed.any(1),largest,-1),windows.argmax(axis=1)])
    saving=np.where(choices>=0,.10*windows[np.arange(len(days)),choices],0.)
    assert (np.diff(saving,axis=0)>=-1e-9).all()
    rows=[]
    for name,sl in (("early",slice(0,21)),("late",slice(21,None))):
        w=support.stats.weights(days[sl])
        for k,label in enumerate(LABELS):
            rate=100*(w@saving[k,sl])/(w@volume[sl])
            lo,hi=np.quantile(rate[1:],[.025,.975])
            rows.append((name,label,len(days[sl]),(choices[k,sl]>=0).sum(),
                         volume[sl].mean(),saving[k,sl].mean(),rate[0],lo,hi))
    table=pd.DataFrame(rows,columns=["period","rule","days","active","recorded_m3_day","removed_m3_day","pct","lo","hi"])
    prim=table[table.rule=="first_F"]
    verdict="meets" if (prim.lo>=1).all() else ("misses" if (prim.hi<1).any() else "inconclusive")
    OUT.mkdir(parents=True,exist_ok=True)
    TABLES.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(OUT/"budget.npz",days=days,times=times,volume=volume,windows=windows,
                        eligible=allowed,choices=choices,saving=saving)
    table.to_csv(TABLES/"summary.csv",index=False)
    (TABLES/"verdict.json").write_text(json.dumps({"first_F":verdict},indent=2)+"\n")
    print(table.to_string(index=False),verdict)


if __name__=="__main__":
    main()
