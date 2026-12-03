"""Expected selected burden at matched clock counts and exact zero-event probability."""
from math import comb, prod
import numpy as np
from verify import independent, audit
from selection import OUT

with np.load(OUT / "observed.npz") as z:
    days, scores, chosen, labels = [z[k] for k in ("days","scores","chosen","minutes")]
for sl in (slice(0,21), slice(21,None)):
    region = np.arange(len(days))[sl]
    positive = (labels[region,:,0]>0).sum(0)
    selections = chosen[region].sum(0)
    n = len(region)
    probability = prod(comb(n-e,k)/comb(n,k) for e,k in zip(positive,selections))
    print("n, positive, F selections, P(zero)",n,positive,selections,probability)
    rows = []
    for w in audit.bootstrap_days(days[sl].astype("datetime64[D]")):
        ids = np.repeat(region,w.astype(int))
        mass = chosen[ids].sum(0)
        expected = np.average(labels[ids].mean(0),weights=mass,axis=0)
        risks = independent(scores,chosen,labels,ids)[:,:2]
        rows.append(np.vstack([expected,risks-expected]))
    values=np.array(rows)
    for j,arm in enumerate(("clock","F-clock","H-clock","N-clock")):
        print(arm,values[0,j],np.percentile(values[1:,j],[2.5,97.5],axis=0).T)
