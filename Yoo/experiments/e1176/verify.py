"""Recreate the primary search for every calibration and evaluation window."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=Path("/home/jio/fcsrl_src/results")
OUT=Path(os.environ.get("E1176_OUT",ROOT/"e1176"))
tables=Path(os.environ.get("E1176_TABLES",HERE))
with np.load(OUT/"actions.npz") as z:
    a,x,days,w,dist=(z[k] for k in ("actions","x","day","weight","dist"))
    for split,sl in (("train",slice(0,81)),("held",slice(81,108)),("dev_raw",slice(108,None))):
        with np.load(ROOT/f"e1122/{split}_0.npz") as ref:
            np.testing.assert_array_equal(days[sl],ref["day"])
            np.testing.assert_array_equal(a[0,sl],ref["zone"][:,z["times"]])
    scale=np.std(x[:81].reshape(-1,9),axis=0)
    manual=np.zeros((3,54,6))
    for d in range(81,135):
        for j in range(6):
            neighbors=sorted(range(81),key=lambda i: np.linalg.norm((x[i,j]-x[d,j])/scale))[:10]
            for arm in range(3):
                manual[arm,d-81,j]=min(sum(abs(a[arm,d,j]-a[0,i,j])) for i in neighbors)
    np.testing.assert_allclose(manual,dist[1,0],atol=1e-7)
    np.testing.assert_array_less(dist[1,0],dist[0,0]+1e-7)
    np.testing.assert_array_less(dist[:,1],dist[:,0]+1e-7)
    draws=w@(manual[2,27:]-manual[1,27:]).mean(1)
row=pd.read_csv(tables/"summary.csv").query("k==10 and metric=='zones' and stat=='distance' and arm=='cut-neutral'").iloc[0]
np.testing.assert_allclose(row[["point","lo","hi"]].astype(float),[draws[0],*np.quantile(draws[1:],[.025,.975])])
print("135 dates and logged flows exact; independent primary 324 windows and paired interval verified.")
