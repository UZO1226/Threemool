"""Check raw neighbor order and sustained-pattern counts by scalar comparisons."""
from pathlib import Path
import os
import numpy as np
import pandas as pd

from support import OUT, TABLES, read

days,raw = read()
with np.load(OUT/"support.npz") as data:
    np.testing.assert_array_equal(days,data["days"])
    times,sd,order,counts = (data[k] for k in ("times","sd","order","counts"))
    for j,t in enumerate(times):
        x = np.column_stack([raw[:,t,:7],raw[:,t-1,7]])
        cut_hold = np.zeros((63,3,2),bool)
        for i in range(63):
            base = raw[i,t-1,7]
            for h_idx,h in enumerate([1,4,12]):
                for b,(low,high) in enumerate(((.86,.94),(.96,1.04))):
                    cut_hold[i,h_idx,b] = all(low*base <= raw[i,n,7] <= high*base for n in range(t,t+h))
        print("t",t,"source dates in cut and hold bands by horizon",cut_hold.sum(0).tolist())
        for i in range(41):
            idx = sorted(range(63),key=lambda k: sum(((x[k]-x[63+i])/sd)**2))
            np.testing.assert_array_equal(idx,order[i,j])
            for k_idx,k in enumerate([10,63]):
                np.testing.assert_array_equal(cut_hold[idx[:k]].sum(0),counts[:,k_idx,i,j])
    for row in pd.read_csv(TABLES/"support.csv").itertuples():
        sl = slice(0,21) if row.period=="early" else slice(21,None)
        h = [1,4,12].index(row.steps)
        k = [10,63].index(row.neighbors)
        hits = counts[h,k,sl]>=row.minimum
        assert [hits.all(-1).sum(), hits[:,:,0].sum(),hits[:,:,1].sum()]==[row.both,row.cut,row.hold]
print("All 246 neighbor lists, donor assignments and 24 summary rows verified.")
