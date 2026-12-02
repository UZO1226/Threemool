"""Separate DO exclusions, physical saturation, and request/actuation differences."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
EPS=1e-6
MAX_FLOW=9000.


def cell(root,seed,stage,world):
    key=dict(seed=seed,stage=stage,world=world)
    path=Path(f"s{seed}")/stage/world
    with np.load(root/"e351_recovery_authority"/path/"candidates.npz") as f, \
            np.load(root/"e350_ammonia_recovery"/path/"repay.npz") as ref:
        for k in ("day","member","code"):
            np.testing.assert_array_equal(f[k],ref[k])
        actor,base,raw,target=f["samples"].transpose(2,0,1)
        trace=ref["trace"]
        sign=ref["ledger"][...,0]
        day,member=f["day"],f["member"]
    post=np.isfinite(base)
    assert not post[:,:2].any()
    measured=trace[:,:,1].astype(np.float32).astype(float)
    nh=np.roll(measured,1,axis=1)
    before=np.roll(measured,2,axis=1)
    do=np.roll(trace[:,:,2].astype(np.float32),1,axis=1)
    risk=post & (np.maximum(nh,2*nh-before)>=4.)
    allowed=risk & (do<=2.)
    np.testing.assert_array_equal(allowed,sign>0)
    at_max=base>=MAX_FLOW-EPS
    p=raw>base+EPS
    b=target>base+EPS
    np.testing.assert_array_equal((allowed & at_max & (p|b)).sum(),0)
    labels={
        "excluded_by_do":risk & ~allowed,
        "at_maximum":allowed & at_max,
        "raw_request_effective":allowed & ~at_max & p,
        "delivered_reference_only":allowed & ~at_max & ~p & b,
        "neither_effective":allowed & ~at_max & ~p & ~b,
    }
    np.testing.assert_array_equal(sum(v.astype(int) for v in labels.values()),risk.astype(int))
    effective_raw=np.maximum(base,raw)
    effective_target=np.maximum(base,target)
    diff=effective_raw!=effective_target
    summary=dict(**key,post=int(post.sum()),risk=int(risk.sum()),allowed=int(allowed.sum()),
                 **{k:int(v.sum()) for k,v in labels.items()},target_effective=int((allowed&b).sum()),
                 executed_difference=int((allowed&diff).sum()),
                 material_difference=int((allowed & (np.abs(effective_raw-effective_target)>EPS)).sum()))
    crossing=post & (nh<=4.) & (measured>4.)
    # Require the same episode and three preceding recovery transitions for every lag.
    crossing[:,:3]=False
    crossing[:,3:] &= post[:,:-3]
    ii,tt=np.where(crossing)
    events=[]
    for i,t in zip(ii,tt):
        for lag in range(4):
            j=t-lag
            events.append(dict(**key,day=day[i],member=int(member[i]),crossing=int(t),lag=lag,
                               measured_nh4=nh[i,j],do_allowed=bool(do[i,j]<=2),risk=bool(risk[i,j]),
                               decision_allowed=bool(allowed[i,j]),at_maximum=bool(at_max[i,j]),
                               base=base[i,j],proposal=actor[i,j],raw_change=raw[i,j]-base[i,j],
                               target_change=target[i,j]-base[i,j]))
    return summary,events


def run(root):
    summaries,events=[],[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                s,e=cell(root,seed,stage,world)
                summaries.append(s)
                events.extend(e)
    frame=pd.DataFrame(summaries)
    archive=pd.read_csv(HERE.parent/"e350/delivery.csv").query("arm=='repay'")
    joined=frame.merge(archive,on=["seed","stage","world"],validate="one_to_one")
    assert len(joined)==20
    np.testing.assert_array_equal(joined.allowed,joined.boost_proposed)
    frame.to_csv(HERE/"opportunities.csv",index=False)
    detail=pd.DataFrame(events)
    detail.to_csv(root/"e351_recovery_authority"/"crossings.csv",index=False)
    detail["raw_available"]=detail.do_allowed & (detail.raw_change>EPS)
    detail["target_available"]=detail.do_allowed & (detail.target_change>EPS)
    totals=detail.groupby("lag").agg(crossings=("day","size"),do_allowed=("do_allowed","sum"),
                                      original_signal=("decision_allowed","sum"),at_maximum=("at_maximum","sum"),
                                      raw_available=("raw_available","sum"),target_available=("target_available","sum"))
    totals.to_csv(HERE/"crossing_leads.csv")
    paired=detail.pivot(index=["seed","stage","world","day","member","crossing"],columns="lag",
                        values=["raw_available","target_available"])
    changes=[]
    for lag in (1,2,3):
        for label in ("raw_available","target_available"):
            current,earlier=paired[(label,0)],paired[(label,lag)]
            changes.append(dict(lag=lag,candidate=label,crossings=len(paired),only_earlier=int((earlier&~current).sum()),
                                only_at_crossing=int((current&~earlier).sum()),both=int((current&earlier).sum())))
    pd.DataFrame(changes).to_csv(HERE/"paired_leads.csv",index=False)
    print(frame.drop(columns=["seed","stage","world"]).sum().to_string())
    print(totals.to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
