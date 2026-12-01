"""Estimate signed endpoint bias slopes with paired date-block resampling."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

PERIODS = ["fit108","early40","late40"]
KINDS = ["low25","high50","low10","low50"]


def samples(n, rng):
    starts = rng.integers(n,size=(5000,(n+6)//7))
    idx = ((starts[:,:,None]+np.arange(7))%n).reshape(5000,-1)[:,:n]
    counts = np.zeros((5000,n),dtype=int)
    np.add.at(counts,(np.arange(5000)[:,None],idx),1)
    return counts


def slopes(t, dates, weights):
    stats = pd.DataFrame(dict(day=t.day, n=1., x=t.length, y=t.error,
                              xx=t.length**2, xy=t.length*t.error))
    totals = stats.groupby("day").sum().reindex(dates,fill_value=0)
    n,x,y,xx,xy = (weights @ totals.to_numpy()).T
    den = n*xx-x*x
    return np.divide(n*xy-x*y,den,out=np.full_like(den,np.nan),where=den>0)


def interval(values):
    valid = values[1:][np.isfinite(values[1:])]
    bounds = np.quantile(valid,[.025,.975]) if len(valid) else [np.nan,np.nan]
    return dict(slope=values[0],lo=bounds[0],hi=bounds[1],valid=len(valid))


def run(root):
    out = root/"e220"
    dates = pd.read_csv(out/"dates.csv")
    rng = np.random.default_rng(220)
    groups, estimates = [], []
    for period in PERIODS:
        ds = dates.loc[dates.period==period,"day"].tolist()
        weights = np.vstack([np.ones(len(ds)),samples(len(ds),rng)])
        for world in ("raw","refit"):
            t = pd.read_csv(out/f"episodes_{world}.csv").query("period==@period").copy()
            t["obs_change"] = t.measured-t.initial
            t["sim_change"] = t.predicted-t.initial
            t["length_band"] = pd.cut(t.length,[3,7,15,31,95],labels=["4-7","8-15","16-31","32+"])
            for stratum, frame in (("all",t),("initial_ge1",t[t.initial>=1])):
                curves = {}
                for kind in KINDS:
                    rows = frame[frame.kind==kind]
                    for band, g in rows.groupby("length_band",observed=False):
                        groups.append(dict(period=period,world=world,stratum=stratum,kind=kind,band=band,
                                           segments=len(g),days=g.day.nunique(),initial_2_to_4=g.initial.between(2,4).sum(),
                                           **g[["initial","obs_change","sim_change","error","error4"]].mean().to_dict()))
                    curves[kind] = slopes(rows,ds,weights)
                    estimates.append(dict(period=period,world=world,stratum=stratum,kind=kind,
                                          **interval(curves[kind])))
                estimates.append(dict(period=period,world=world,stratum=stratum,kind="low25_minus_high50",
                                      **interval(curves["low25"]-curves["high50"])))
    estimates = pd.DataFrame(estimates)
    estimates.to_csv(out/"slopes.csv",index=False)
    pd.DataFrame(groups).to_csv(out/"bands.csv",index=False)
    print(estimates.query("stratum=='all' and kind in ['low25','high50','low25_minus_high50']").round(4).to_string(index=False))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
