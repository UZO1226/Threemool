"""Summarize paired projected paths with the locked date and seed resampling."""
from itertools import product
import runpy
import numpy as np
import pandas as pd
from timing import HERE, OUT, NAMES, SOURCE, INDICES, TABLES, WORLDS, allowed_days

PAIRS = [(0,2), (1,2), (0,1)] + [(a,4) for a in range(4)]
METRICS = ("air_m3","nh4_min","do_min")


def main():
    days = allowed_days()
    daily = np.empty((2,8,5,len(days),3))
    distortion = []
    for w,s in product(range(2),range(8)):
        name = f"{WORLDS[w]}_{s}.npz"
        with np.load(OUT/name) as z, np.load(SOURCE/name) as src:
            v = z["values"]
            air, nh, do = v.transpose(3,0,1,2)
            shifts = air[:4] - src["values"][INDICES,...,0]
        for i in range(4):
            distortion.append([WORLDS[w],s,NAMES[i],np.abs(shifts[i]).mean(),np.max(abs(shifts[i]))])
        per_path = np.stack([air.sum(-1)/4,15*(nh>4).sum(-1),15*(do>2).sum(-1)],axis=-1)
        daily[w,s] = per_path.reshape(5,len(days),5,3).mean(2)
    blocks = runpy.run_path(str(HERE.parent/"e1121/report.py"))["weights"](np.array(days))
    seeds = np.vstack([np.arange(8), np.random.default_rng(198).integers(8,size=(399,8))])
    draws = np.stack([np.einsum("wsadk,d->wak",daily[:,ss],ww)/8 for ss,ww in zip(seeds,blocks)])
    rows, gates = [], []
    means = daily.mean(3)
    for a,b in PAIRS:
        diff = draws[:,:,a]-draws[:,:,b]
        for w,k in product(range(2), range(3)):
            rows.append([NAMES[a],NAMES[b],WORLDS[w],METRICS[k],diff[0,w,k],*np.quantile(diff[1:,w,k],[.025,.975])])
        delta = means[:,:,a,1:] - means[:,:,b,1:]
        passed = (delta<=0 if b==4 else delta<0).all(axis=0)
        for s,checks in enumerate(passed):
            gates.append([NAMES[a],NAMES[b],s,*checks,checks.all()])
    TABLES.mkdir(parents=True, exist_ok=True)
    gs = pd.DataFrame(gates,columns="arm ref seed nh4 do joint".split())
    gs.to_csv(TABLES/"seeds.csv",index=False)
    pd.DataFrame(rows, columns="arm ref world metric delta lo hi".split()).to_csv(TABLES/"contrasts.csv",index=False)
    pd.DataFrame(distortion,columns="world seed arm mean_abs_m3h max_abs_m3h".split()).to_csv(TABLES/"distortion.csv",index=False)
    levels = pd.DataFrame(draws[0].reshape(-1,3),index=pd.MultiIndex.from_product([WORLDS,NAMES],names=["world","arm"]),columns=METRICS)
    levels.to_csv(TABLES/"levels.csv")
    print(levels.round(2))
    print(gs.groupby(["arm","ref"])[["nh4","do","joint"]].sum())


if __name__ == "__main__":
    main()
