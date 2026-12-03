"""Paired day-block uncertainty and preregistered decisions."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from quota import HERE, OUT, NAMES
sys.path.insert(0,str(HERE.parent/"e1160"))
from transfer import stats, METRICS

TABLES=Path(os.getenv("E1164_TABLES",HERE))


def main():
    panels=[]
    targets=[]
    for fit in range(113101,113109):
        with np.load(OUT/f"fit_{fit}.npz") as z:
            if panels:
                np.testing.assert_array_equal(days,z["day"])
            days=z["day"]
            panels.append(z["panel"].reshape(2,len(NAMES),27,5,4).mean(axis=3))
            targets.append(z["target"])
    means=np.einsum("bd,wadm->bwam",stats.weights(days),np.mean(panels,axis=0))
    values=means-means[:,:,:1]
    values[...,0]*=-100/means[:,:,:1,0]
    rows=[]
    gates={}
    for w,world in enumerate(("recorded","clock")):
        arms={arm:values[:,w,k] for k,arm in enumerate(NAMES[1:],1)}
        arms["matched_clock_minus_recorded"]=arms["matched_clock"]-arms["matched_recorded"]
        arms["F_cap_minus_H_cap"]=arms["F_cap"]-arms["H_cap"]
        for name,v in arms.items():
            for k,metric in enumerate(METRICS):
                rows.append([world,name,metric,*stats.summary(v[:,k]),np.quantile(v[1:,k],.95)])
        f=arms["F_cap"]
        gates[world]=bool(f[0,0]>=1 and np.quantile(f[1:,0],.025)>0 and
                          np.all(np.quantile(f[1:,1:],.95,axis=0)<=stats.LIMIT))
        if w==1:
            _,lo,hi,_=stats.summary(arms["matched_clock_minus_recorded"][:,1])
            direction="higher" if lo>0 else "lower" if hi<0 else "unresolved"
    verdict=dict(matched_clock_nh4=direction,cap_by_world=gates,cap_both=all(gates.values()),
                 matched_mean_cuts=float(np.mean(targets)))
    TABLES.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows,columns=["world","arm","metric","point","lo","hi","draws","upper95"]).to_csv(TABLES/"results.csv",index=False)
    (TABLES/"verdict.json").write_text(json.dumps(verdict,indent=2)+"\n")


if __name__=="__main__":
    main()
