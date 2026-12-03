"""Verify frozen adjustment against the input CSV and explicit within-pair swaps."""
import csv
from itertools import product

import numpy as np
import pandas as pd
from adjustment import OUT,TABLES,precision

with np.load(OUT/"adjustment.npz") as z:
    days=z["days"]
    daily={d:[] for d in days}
    with precision.support.SOURCE.open() as f:
        for row in csv.DictReader(f,delimiter="\t"):
            d=row["DATETIME"][:10]
            if d>days[-1]:break
            if d in daily:
                daily[d].append(row)
    x=[]
    y=[]
    for d in days:
        rows=daily[d]
        assert len(rows)==96 and rows[0]["DATETIME"].endswith("00:12:00")
        x.append(float(rows[0]["Q_inf"]))
        nh=[float(r["NH4"]) for r in rows[1:]]
        do=[max(float(r["DO_"+str(j)]) for j in range(1,4)) for r in rows[1:]]
        air=sum(sum(float(r["Q_air_"+str(j)]) for j in range(1,6)) for r in rows[:-1])/4
        y.append([air,np.mean(nh),sum(n>4 for n in nh)*15,sum(v>2 for v in do)*15])
    x,y=np.array(x),np.array(y)
    np.testing.assert_array_equal(x,z["x"])
    np.testing.assert_allclose(y,z["y"])
    def adjacent(idx):
        chunks=np.split(idx,np.where(np.diff(days[idx].astype("datetime64[D]").astype(int))!=1)[0]+1)
        return np.array([(a,b) for c in chunks for a,b in zip(c[::2],c[1::2])])
    fit=adjacent(np.arange(63))
    np.testing.assert_array_equal(fit,z["fit_pairs"])
    dx=np.diff(x[fit],axis=1)
    slope=np.linalg.lstsq(dx,y[fit[:,1]]-y[fit[:,0]],rcond=None)[0][0]
    np.testing.assert_allclose(slope,z["slope"])
    resid=y-x[:,None]*slope
    table=pd.read_csv(TABLES/"summary.csv")
    for period,idx in (("early",np.arange(63,84)),("late",np.arange(84,104))):
        pairs=adjacent(idx)
        np.testing.assert_array_equal(pairs,z[period+"_pairs"])
        out=[]
        for labels in product([False,True],repeat=len(pairs)):
            a,b=zip(*(pair[::-1] if reverse else pair for pair,reverse in zip(pairs,labels)))
            gap=resid[list(a)].mean(0)-resid[list(b)].mean(0)
            gap[0]*=-100/y[list(b),0].mean()
            out.append(gap)
        np.testing.assert_allclose(out,z[period+"_adjusted"],atol=1e-10)
        ref=np.sort(out,axis=0)[int(np.ceil(.95*len(out)))-1]
        np.testing.assert_allclose(table[table.period==period].adjusted_q95,ref)
print("104 measured daily vectors, 30 training pairs, slopes and 1280 four-metric assignments verified.")
