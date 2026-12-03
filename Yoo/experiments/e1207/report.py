"""Pair each simulated day and policy seed across schedules before resampling."""
from itertools import product
import numpy as np
import pandas as pd

from replay import NAMES, OUT, TABLES, HERE, allowed_days
import runpy
weights = runpy.run_path(str(HERE.parent/"e1121/report.py"))["weights"]

WORLDS = ("v11","past148")
PAIRS = ((2,3),(2,4),(3,4),(0,1))


def main():
    days = allowed_days()
    daily = np.empty((2,8,5,len(days),3))
    for w, s in product(range(2), range(8)):
        with np.load(OUT/f"{WORLDS[w]}_{s}.npz") as z:
            np.testing.assert_array_equal(z["days"],days)
            np.testing.assert_array_equal(z["schedules"],NAMES)
            air, nh, do = z["values"].transpose(3,0,1,2)
        ep = np.stack([air.sum(-1)*.25,(nh>4).sum(-1)*15,(do>2).sum(-1)*15], axis=-1)
        daily[w,s] = ep.reshape(5,len(days),5,3).mean(axis=2)
    np.savez_compressed(OUT/"daily.npz",daily=daily,days=days)
    rng = np.random.default_rng(198)
    draws = np.vstack([np.arange(8),rng.integers(8,size=(399,8))])
    res = []
    for seeds,wts in zip(draws,weights(np.array(days))):
        res.append(np.einsum("wsndk,d->wnk",daily[:,seeds],wts)/8)
    res = np.stack(res)
    contrasts = []
    counts = []
    for a,b in PAIRS:
        mean = daily[:,:,a].mean(axis=2)-daily[:,:,b].mean(axis=2)
        both = (mean[...,1:]<0).all(axis=(0,2))
        reverse = (mean[...,1:]>0).all(axis=(0,2))
        counts.append([NAMES[a],NAMES[b],int(both.sum()),int(reverse.sum())])
        estimates = res[:,:,a] - res[:,:,b]
        for w,k in product(range(2),range(3)):
            lo,hi = np.quantile(estimates[1:,w,k],[.025,.975])
            contrasts.append([NAMES[a],NAMES[b],WORLDS[w],("air_m3","nh4_min","do_min")[k],
                              estimates[0,w,k],lo,hi])
    TABLES.mkdir(exist_ok=True,parents=True)
    frame = pd.DataFrame(contrasts,columns="first second world metric delta lo hi".split())
    frame.to_csv(TABLES/"contrasts.csv",index=False)
    wins = pd.DataFrame(counts,columns="first second wins reverse_wins".split())
    wins.to_csv(TABLES/"wins.csv",index=False)
    print(wins.to_string(index=False))
    print(frame[frame.metric!="air_m3"].round(3).to_string(index=False))
    print("primary gate",int(wins.iloc[0].wins)>=7)


if __name__=="__main__":
    main()
