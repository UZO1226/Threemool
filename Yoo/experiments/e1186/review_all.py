"""Reintegrate requested and available slots using measured airflow."""
import numpy as np
from budget import ROOT,support

d, raw=support.read()
days=d[63:]
flow=raw[63:,:95,7]
with np.load(ROOT/"e1183/decisions.npz") as z, np.load(ROOT/"e1121/cutoffs.npz") as q:
    np.testing.assert_array_equal(z["days"],days)
    allowed=z["scores"][list(z["arms"]).index("feasibility"),list(z["sources"]).index("last")]<=q["feasibility"][0]
starts=support.TIMES
vol=flow.sum(1)*.25
windows=np.stack([flow[:,t:t+12].sum(1)*.25 for t in starts],axis=1)
with np.load(ROOT/"e1186/budget.npz") as old:
    np.testing.assert_allclose(windows,old["windows"])
    np.testing.assert_array_equal(allowed,old["eligible"])
for sl in (slice(0,21),slice(21,None)):
    w=support.stats.weights(days[sl])
    v=vol[sl]
    air=windows[sl]
    mask=allowed[sl]
    active=mask.any(1)
    print("requested per slot",mask.sum(0),"mean slot volume",air.mean(0))
    for name,quantity in (("all F",(mask*air).sum(1)),("all six",air.sum(1)),
                          ("largest F",np.where(mask,air,0).max(1)),
                          ("largest unrestricted on active days",air.max(1)*active)):
        ratio=10*(w@quantity)/(w@v)
        print(name,ratio[0],np.quantile(ratio[1:],[.025,.975]))
    print("mean slot ratio times active fraction (not a bound)",10*air.sum()/(6*v.sum())*active.mean())
