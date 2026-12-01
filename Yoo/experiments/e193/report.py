"""Summarize realized daily air, the feedback residual, and matched Park comparisons."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

TOL=1e-7
METRICS=["air","nh","do","cost"]
ARMS=("selector","high_cut","repay","shield_selector","shield_high")


def episode_table(raw,prefix,seed):
    tables=[]
    for arm in ARMS:
        archived=arm in ("selector","high_cut")
        directory=raw.parent/"e192" if archived else raw
        with np.load(directory/f"p{prefix}_s{seed}"/(arm+".npz")) as f:
            nh=(f["nh4" if archived else "nh"]>4).sum(1)
            do=(f["max_do" if archived else "do"]>2).sum(1)
            flow=f["air"]
            idx=pd.MultiIndex.from_arrays([f["day"],f["member"]],names=["day","member"])
            d=pd.DataFrame(dict(air=flow.sum(1)*.25,nh=15*nh,do=15*do,cost=nh+do),index=idx)
            d["proposed_air"]=(np.clip(f["selected"].astype(float),-1.,1.)+1).sum(1)*1125
            if arm=="high_cut":
                d["exposed"]=(f["executed"]!=f["selected"]).any(1)
            if arm=="repay":
                d["added"]=f["charge"].sum(1)
                d["paid"]=f["paid"].sum(1)
                balance=f["balance"]
                d["balance"]=balance[:,-1]
                # Describe which part of the final balance still had a later eligible time.
                t=np.arange(balance.shape[1])
                last=np.where(f["nh_before"]<=2,t,-1).max(axis=1)
                d["added_after_last_low"]=(f["charge"]*(t>last[:,None])).sum(axis=1)
                d["left_at_last_low"]=np.where(last>=0,balance[np.arange(len(last)),last],0.)
                np.testing.assert_allclose(d.balance,d.added_after_last_low+d.left_at_last_low,
                                           rtol=0,atol=1e-7)
            if arm=="shield_high":
                alternate=f["shadow_air"]
                d["shield_probes"]=np.isfinite(alternate).sum(1)
                d["shield_equal"]=(abs(flow-alternate)<=1e-6).sum(1)
            assert d.index.is_unique and len(d)==200
            if tables:
                assert d.index.equals(tables[0].index)
            tables.append(d.assign(arm=arm))
    return pd.concat(tables).reset_index().assign(prefix=prefix,seed=seed)


def match(a,b):
    return (a-b).abs()<=np.maximum(TOL,b*.005)


def summarize(group):
    byarm={arm:group[group.arm==arm].set_index(["day","member"]) for arm in ARMS}
    sel,high,repay,guard,guard_high=map(byarm.get,ARMS)
    e=high.exposed.astype(bool).groupby(level="day").any()
    daily=(repay[METRICS]-sel[METRICS]).groupby(level="day").mean()
    daily["base_air"]=sel.air.groupby(level="day").mean()
    daily["match"]=match(daily.air+daily.base_air,daily.base_air)
    daily["exposed"]=e
    met=repay[METRICS].mean()-sel[METRICS].mean()
    r=dict(n_dates=len(daily),n_exposed=e.sum(),dates_match=daily.match.sum(),
           exposed_match=daily.loc[e,"match"].sum(),members_match=match(repay.air,sel.air).sum(),
           added=repay.added.mean(),paid=repay.paid.mean(),balance=repay.balance.mean(),
           feedback=(repay.proposed_air-sel.proposed_air).mean(),
           late_added=repay.added_after_last_low.mean(),left_at_last_low=repay.left_at_last_low.mean(),
           nh_exposed=daily.loc[e,"nh"].mean(),do_exposed=daily.loc[e,"do"].mean(),
           nh_other=daily.loc[~e,"nh"].mean(),do_other=daily.loc[~e,"do"].mean(),
           **{"delta_"+k:float(met[k]) for k in METRICS})
    assert abs(r["delta_air"]-r["balance"]-r["feedback"])<TOL
    r["air_matched"]=(r["dates_match"]>=.8*len(daily) and e.any() and r["exposed_match"]>=.8*e.sum()
                      and abs(met.air)<=max(TOL,.005*sel.air.mean()))
    r["timing"]=r["air_matched"] and met.nh< -TOL
    r["three"]=met.air< -TOL and met.nh< -TOL and met["do"]<=TOL
    r["cost_within"]=repay.cost.mean()<=12+TOL
    diff=guard_high[METRICS].mean()-guard[METRICS].mean()
    r.update({"shield_delta_"+k:float(diff[k]) for k in METRICS})
    r["shield_near"]=abs(diff.nh)<2
    r["shield_probes"]=int(guard_high.shield_probes.sum())
    r["shield_equal"]=int(guard_high.shield_equal.sum())
    return r,daily.reset_index()


def main(raw,out):
    episodes=pd.concat([episode_table(raw,p,s) for p in (108,148) for s in range(10,15)],ignore_index=True)
    episodes.to_csv(raw/"episodes.csv.gz",index=False)
    episodes.groupby(["prefix","seed","arm"])[METRICS].mean().to_csv(out/"means.csv")
    rows,days=[],[]
    for (prefix,seed),g in episodes.groupby(["prefix","seed"]):
        row,day=summarize(g)
        rows.append(dict(prefix=prefix,seed=seed,**row))
        days.append(day.assign(prefix=prefix,seed=seed))
    pd.concat(days).to_csv(raw/"days.csv",index=False)
    stats=pd.DataFrame(rows)
    stats.to_csv(out/"paired.csv",index=False)
    print(stats.groupby("prefix")[["air_matched","timing","three","cost_within","shield_near","shield_probes","shield_equal"]].sum().to_string())
    print(stats.groupby("prefix")[["delta_air","delta_nh","delta_do","delta_cost","added","paid","balance","feedback",
          "shield_delta_air","shield_delta_nh","shield_delta_do","shield_delta_cost"]].mean().round(3).to_string())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("raw",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    main(args.raw,args.out)
