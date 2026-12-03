"""Recompute the registered AUC difference using all possible within-day pairs."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
out=Path(os.environ.get("E1175_OUT","/home/jio/fcsrl_src/results/e1175"))
table=Path(os.environ.get("E1175_TABLES",here))
with np.load(out/"scores.npz") as z:
    y=z["target"]
    counts=np.stack([np.load(out/f"fit_{fit}.npz")["do_max"] for fit in range(113101,113109)])
    risks=(counts>2).sum(axis=(0,3))/40
    np.testing.assert_array_equal(risks,z["prob"])
    days=np.flatnonzero(y.any(1)&(~y).any(1))
    auc=[]
    for p in risks:
        daily=[]
        for d in days:
            delta=p[d,y[d],None]-p[d,~y[d]][None,:]
            daily.append((delta>0).mean()+.5*(delta==0).mean())
        auc.append(daily)
    auc=np.array(auc)
    np.testing.assert_allclose(auc,z["daily_auc"][:4])
    weight=z["weights"][:,days]
    sums=weight.sum(1)
    draws=weight[sums>0]@(auc[0]-auc[3])/sums[sums>0]
row=pd.read_csv(table/"summary.csv").query("comparison=='RR-FF'").iloc[0]
np.testing.assert_allclose([draws[0],*np.quantile(draws[1:],[.025,.975])],row[["point","lo","hi"]].astype(float))
print("All eligible-day positive/negative pairs and main bootstrap endpoints reproduced.")
