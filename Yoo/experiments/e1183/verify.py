"""Reconstruct concentration and decision comparisons from scalar raw-time joins."""
from bisect import bisect_right
import csv
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

from audit import ARMS, DATA, PERIODS, RAW, ROOT, SOURCES, TABLES, blocks

with np.load(RAW/"decisions.npz") as z:
    days, steps, query, stamp, value, scores, cut, thresholds = [
        z[k] for k in ("days","steps","query","stamps","values","scores","cut","thresholds")]
with (DATA/"train_val_test_online_dataset.csv").open() as f:
    origin = datetime.fromisoformat(next(csv.DictReader(f,delimiter="\t"))["DATETIME"])
by_day = {d:([],[]) for d in days}
with (DATA/"train_val_test_dynamic_influent.csv").open() as f:
    reader = csv.DictReader(f,delimiter="\t")
    next(reader)
    for row in reader:
        t = float(row["Time"])
        d = (origin + timedelta(days=t)).date().isoformat()
        if d > days[-1]:
            break
        if d in by_day:
            by_day[d][0].append(t)
            by_day[d][1].append(float(row["S_NH"]))
for i,d in enumerate(days):
    clock, vals = by_day[d]
    for j,step in enumerate(steps):
        elapsed = (datetime.fromisoformat(d)+timedelta(minutes=int(12+15*step))-origin).total_seconds()/86400
        p = bisect_right(clock,elapsed)-1
        q = bisect_right(clock,elapsed-1/24)-1
        linear = vals[p]+(vals[p+1]-vals[p])*(elapsed-clock[p])/(clock[p+1]-clock[p])
        np.testing.assert_allclose(value[:,i,j],[linear,vals[p],vals[q]],rtol=0,atol=1e-10)
        np.testing.assert_array_equal(stamp[:,i,j],[clock[p] if elapsed==clock[p] else clock[p+1],clock[p],clock[q]])
        assert query[i,j]==elapsed
with np.load(ROOT/"e1150/inputs.npz") as old, np.load(ROOT/"e1121/cutoffs.npz") as rules:
    for a,arm in enumerate(ARMS):
        np.testing.assert_array_equal(thresholds[a],rules[arm][0])
        if a<2:
            rows = np.searchsorted(old["day"],days)
            stored = old["priorities"][a].T[rows]
            np.testing.assert_array_equal(cut[a,0],stored<=rules[arm][0])
np.testing.assert_array_equal(cut,scores<=thresholds[:,None,None,:])
assert not np.any(np.diff(scores[2],axis=0))
table = pd.read_csv(TABLES/"summary.csv").set_index(["period","arm","source"])
for period,sl in PERIODS:
    for a,arm in enumerate(ARMS):
        for s in (1,2):
            r = table.loc[(period,arm,SOURCES[s])]
            delta = cut[a,s,sl].astype(int)-cut[a,0,sl]
            assert (r.windows,r.native_cut,r.lost_cut,r.gained_cut,r.flips)==(
                delta.size,cut[a,0,sl].sum(),(delta==-1).sum(),(delta==1).sum(),np.count_nonzero(delta))
            w = blocks.weights(days[sl])
            rates = np.average(np.abs(delta),axis=1)
            np.testing.assert_allclose([r.fraction,r.lo,r.hi],
                [rates.mean(),*np.quantile(w[1:]@rates,[.025,.975])],atol=1e-12)
print("246 raw timestamp joins, frozen q20 cutoffs, native F/H actions, NH4 control and 12 paired summaries verified.")
