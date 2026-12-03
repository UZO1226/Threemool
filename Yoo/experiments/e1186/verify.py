"""Recount daily saved air from CSV and frozen scores without window matrices."""
import csv
import json
import numpy as np
import pandas as pd
from budget import ROOT,OUT,TABLES,support

with np.load(OUT/"budget.npz") as z:
    days=z["days"]
    starts=z["times"]
    vol=z["volume"]
    saving=z["saving"]
    choices=z["choices"]
flows={d:{} for d in days}
with support.SOURCE.open() as f:
    for row in csv.DictReader(f,delimiter="\t"):
        d,clock=row["DATETIME"].split()
        if d>days[-1]:break
        if d in flows:
            t=(int(clock[:2])*60+int(clock[3:5])-12)//15
            assert clock==f"{(12+15*t)//60:02d}:{(12+15*t)%60:02d}:00" and t not in flows[d]
            flows[d][t]=sum(float(row[f"Q_air_{i}"]) for i in range(1,6))
with np.load(ROOT/"e1183/decisions.npz") as z:
    np.testing.assert_array_equal(z["days"],days)
    score=z["scores"][list(z["arms"]).index("feasibility"),list(z["sources"]).index("last")]
with np.load(ROOT/"e1121/cutoffs.npz") as ref:
    threshold=ref["feasibility"][0]
for i,d in enumerate(days):
    q=flows[d]
    assert set(q)==set(range(96))
    baseline=sum(q[t]/4 for t in range(95))
    np.testing.assert_allclose(baseline,vol[i])
    active=[j for j in range(6) if score[i,j]<=threshold[j]]
    def capacity(j):
        return sum(q[t]/4 for t in range(starts[j],starts[j]+12))
    selected=[active[0] if active else -1,max(active,key=capacity) if active else -1,max(range(6),key=capacity)]
    np.testing.assert_array_equal(selected,choices[:,i])
    for k,j in enumerate(selected):
        revised=sum(q[t]*(.9 if j>=0 and starts[j]<=t<starts[j]+12 else 1.)/4 for t in range(95))
        np.testing.assert_allclose(baseline-revised,saving[k,i],atol=1e-9)
tab=pd.read_csv(TABLES/"summary.csv")
for r in tab.itertuples():
    k=["first_F","largest_F","largest_any"].index(r.rule)
    sl=slice(0,21) if r.period=="early" else slice(21,None)
    w=support.stats.weights(days[sl])
    ratios=np.array([100*sum(x*saving[k,sl])/sum(x*vol[sl]) for x in w])
    np.testing.assert_allclose([r.pct,r.lo,r.hi],[ratios[0],*np.quantile(ratios[1:],[.025,.975])])
    assert r.active==sum(choices[k,sl]>=0)
assert json.loads((TABLES/"verdict.json").read_text())["first_F"]=="misses" and tab[tab.rule=="first_F"].hi.max()<1
print("41 date grids, 123 schedule edits, original q20 and 6 block intervals verified from source.")
