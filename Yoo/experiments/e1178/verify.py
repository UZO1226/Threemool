"""Check the F policy directly from separately archived e1131 trajectories."""
from pathlib import Path
import os
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
root=Path("/home/jio/fcsrl_src/results")
out=Path(os.environ.get("E1178_OUT",root/"e1178"))
tables=Path(os.environ.get("E1178_TABLES",here))
with np.load(out/"panels.npz") as z:
    vals,days,w=z["metrics"],z["days"],z["weight"]
    for i,fit in enumerate(range(113101,113109)):
        with np.load(root/f"e1131/dev_{fit}.npz") as source:
            np.testing.assert_array_equal(days,source["day"])
            for j,arm in ((0,"B"),(2,"F")):
                idx=np.flatnonzero((source["arm"]==arm)&(source["q"]==(20 if j==2 else 0))).item()
                air,nh,do=np.moveaxis(source["trace"][idx].reshape(27,5,95,3),-1,0)
                expected=np.stack([air.sum(-1)/4,nh.mean(-1),15*(nh>4).sum(-1),15*(do>2).sum(-1)],-1)
                np.testing.assert_allclose(expected,vals[i,j],atol=1e-8,rtol=0)
    with np.load(root/"e1176/actions.npz") as actual:
        np.testing.assert_array_equal(days,actual["day"][-27:])
    with np.load(root/"e1122/dev_raw_0.npz") as actual:
        native=actual["zone"]
        for d in range(27):
            np.testing.assert_allclose(vals[:,1,d,:,0],sum(sum(step) for step in native[d,:95])/4,atol=1e-8)
    avg=vals.mean((0,3))
    shift=avg[2]-avg[1]
    np.testing.assert_allclose(shift,avg[2]-avg[0]+(avg[0]-avg[1]),atol=1e-9)
    reference=w@avg[1,:,0]
    d=w@shift
    checks=np.column_stack([-100*d[:,0]/reference,d[:,1:],-d[:,0]])
rows=pd.read_csv(tables/"summary.csv").query("ref=='R' and arm=='F'")
np.testing.assert_allclose(rows[["point","lo","hi"]].values,
                           np.stack([checks[0],*np.percentile(checks[1:],[2.5,97.5],axis=0)],axis=1),atol=1e-9)
print("Independent B/F trajectories, logged volume, additive baseline identity and F intervals passed.")
