"""Aggregate each policy seed first, then apply the registered joint gates."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

TOL = 1e-7
ARMS = ("selector","low_cut","mid_cut","high_cut","raise","actor")
METRICS = ["air_m3","nh_min","do_min","cost"]


def read_arm(path, prefix, seed, arm):
    with np.load(path) as f:
        nh=(f["nh4"]>4).sum(axis=1)
        do=(f["max_do"]>2).sum(axis=1)
        d=pd.DataFrame(dict(prefix=prefix,seed=seed,arm=arm,day=f["day"],member=f["member"],
                            air_m3=.25*f["air"].sum(axis=1),nh_min=15*nh,do_min=15*do,cost=nh+do,
                            reverted=(f["executed"]!=f["selected"]).sum(axis=1)))
        for i,name in enumerate(ARMS[1:5],1):
            d["count_"+name]=(f["kind"]==i).sum(axis=1)
    assert len(d)==200 and d.day.nunique()==40 and d.member.nunique()==5
    return d


def compare(prefix, seed, group):
    means=group.groupby("arm")[METRICS].mean()
    diff=means-means.loc["selector"]
    gain=diff.loc["actor","do_min"]
    rows=[]
    for arm in ARMS[1:5]:
        d=diff.loc[arm]
        visits=group[group.arm==arm]
        source=group[group.arm=="selector"]["count_"+arm].sum()
        nh=d.nh_min < -TOL
        retained=gain>TOL and d.do_min < gain/2-TOL
        rows.append(dict(prefix=prefix,seed=seed,arm=arm,actor_do_gain=gain,
                         selector_opportunities=source,reverted=visits.reverted.sum(),
                         affected_episodes=(visits.reverted>0).sum(),
                         affected_days=visits[visits.reverted>0].day.nunique(),
                         **{"delta_"+k:v for k,v in d.items()},
                         nh_improves=nh,do_retained=retained,joint=nh and retained,
                         joint_air=nh and retained and d.air_m3<=TOL,
                         three_metrics=nh and d.air_m3<=TOL and d.do_min<=TOL,
                         cost_within=means.loc[arm,"cost"]<=12+TOL))
    residual=diff.loc["actor"]-diff.loc[list(ARMS[1:5])].sum()
    return rows,dict(prefix=prefix,seed=seed,**residual.to_dict())


def main(raw, out):
    tables=[read_arm(raw/f"p{p}_s{s}"/(a+".npz"),p,s,a)
            for p in (108,148) for s in range(10,15) for a in ARMS]
    daily=pd.concat(tables,ignore_index=True)
    daily.to_csv(raw/"daily.csv.gz",index=False)
    daily.groupby(["prefix","seed","arm"])[METRICS].mean().to_csv(out/"policy_means.csv")
    rows,residuals=[],[]
    for (p,s),g in daily.groupby(["prefix","seed"]):
        r,n=compare(p,s,g)
        rows+=r
        residuals.append(n)
    effects=pd.DataFrame(rows)
    effects.to_csv(out/"contrasts.csv",index=False)
    pd.DataFrame(residuals).to_csv(out/"nonadditivity.csv",index=False)
    print(effects.groupby(["prefix","arm"])[["selector_opportunities","reverted","nh_improves","do_retained",
                                           "joint","joint_air","three_metrics","cost_within"]].sum().to_string())
    print(effects.groupby(["prefix","arm"])[["delta_air_m3","delta_nh_min","delta_do_min","delta_cost"]].mean().round(4).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    main(a.raw,a.out)
