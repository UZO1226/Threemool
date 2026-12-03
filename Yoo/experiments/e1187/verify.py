"""Check raw measurements, paired SciPy null distributions and joint event counts."""
import csv
import itertools

import numpy as np
import pandas as pd
from scipy.stats import permutation_test

from precision import OUT,TABLES,METRICS,MARGINS,support

with np.load(OUT/"placebo.npz") as z:
    days=z["days"]
    measures=z["metrics"]
    pairs=[z[p+"_pairs"] for p in ("early","late")]
    distributions=[z[p+"_diff"] for p in ("early","late")]
records={d:[] for d in days}
with support.SOURCE.open() as f:
    for r in csv.DictReader(f,delimiter="\t"):
        d=r["DATETIME"][:10]
        if d>days[-1]:break
        if d in records:
            records[d].append(r)
for i,d in enumerate(days):
    rows=records[d]
    assert len(rows)==96
    air=sum(sum(float(r[f"Q_air_{j}"]) for j in range(1,6)) for r in rows[:-1])/4
    nh=[float(r["NH4"]) for r in rows[1:]]
    do=[max(float(r[k]) for k in ("DO_1","DO_2","DO_3")) for r in rows[1:]]
    np.testing.assert_allclose(measures[i],[air,sum(nh)/95,15*sum(v>4 for v in nh),15*sum(v>2 for v in do)])
table=pd.read_csv(TABLES/"summary.csv").set_index(["period","metric"])
detail=pd.read_csv(TABLES/"assignments.csv").set_index("period")
for p,pp,values,ix in zip(("early","late"),pairs,distributions,(np.arange(21),np.arange(21,41))):
    # Partition consecutive runs, then take the disjoint first, third, ... edges.
    tt=days[ix].astype("datetime64[D]").astype(int)
    runs=np.split(ix,np.flatnonzero(np.diff(tt)!=1)+1)
    expected=[(int(a),int(b)) for run in runs for a,b in zip(run[::2],run[1::2])]
    np.testing.assert_array_equal(pp,expected)
    for j,met in enumerate(METRICS):
        d=measures[pp[:,0],j]-measures[pp[:,1],j]
        null=permutation_test((d,),np.mean,permutation_type="samples",n_resamples=np.inf).null_distribution
        if j==0:
            mean_air=measures[pp,0].mean()
            null=-100*null/(mean_air-null/2)
        np.testing.assert_allclose(np.sort(null),np.sort(values[:,j]),atol=1e-10)
        q=np.sort(null)[int(np.ceil(.95*len(null)))-1]
        np.testing.assert_allclose(table.loc[(p,met),"q95"],q,atol=1e-10)
    joined=[]
    count=0
    for perm in itertools.product((False,True),repeat=len(pp)):
        aa,bb=zip(*(pair[::-1] if reverse else pair for pair,reverse in zip(pp,perm)))
        a=measures[list(aa)].sum(0)
        b=measures[list(bb)].sum(0)
        gap=(a-b)/len(pp)
        gap[0]=(1-a[0]/b[0])*100
        count+=int(gap[0]>=1 and np.all(gap[1:]<=MARGINS[1:]))
        joined.append(np.max(gap/MARGINS))
    assert len(joined)==detail.loc[p,"assignments"] and count==detail.loc[p,"nominal_count"]
    np.testing.assert_allclose(detail.loc[p,"q95_max_ratio"],np.quantile(joined,.95,method="inverted_cdf"))
print("41 raw days, 18 disjoint calendar pairs, eight exact SciPy distributions and both joint counts verified.")
