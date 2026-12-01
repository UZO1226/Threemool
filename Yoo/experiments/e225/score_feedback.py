"""Compute period and date constraints against unfloored and floored record replay."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from feedback_pairs import ARMS
from shared_schedule import inputs, metrics, replay


def collect(root, world, arm):
    fields={k:[] for k in ("day","member","trace","scales","source")}
    for shard in (0,1):
        with np.load(root/f"e225/{world}/{arm}_{shard}.npz") as z:
            for key in fields:
                fields[key].append(z[key].transpose(1,0,2) if key=="scales" else z[key])
    data={k:np.concatenate(v) for k,v in fields.items()}
    order=np.lexsort((data["member"],data["day"]))
    return {k:v[order] for k,v in data.items()}


def baselines(root,w,dates):
    with np.load(root/f"e217/early/{w}/record/record.npz") as z:
        ix={(d,m):i for i,(d,m) in enumerate(zip(z["day"],z["member"]))}
        take=[[ix[d,m] for m in range(5)] for d in dates]
        plain=np.stack([z[k][take] for k in ("air","nh4","max_do")],axis=-1)
    # Recreate the symmetric reference directly from the same recorded commands.
    original_dates,env,lower=inputs(root,w)
    np.testing.assert_array_equal(dates,original_dates)
    ones=np.ones((len(dates),1,8))
    with_floor=np.stack([replay(env,dates,m,ones,lower)[:,0] for m in range(5)],axis=1)
    return dict(record=plain,record_floor=with_floor)


def run(root):
    out=root/"e225"
    rows=[];summary=[];member_rows=[]
    ix=((np.random.default_rng(225).integers(0,34,(5000,5,1))+np.arange(7))%34).reshape(5000,35)[:,:34]
    for w in ("raw","refit"):
        known_dates=collect(root,w,ARMS[0])["day"][::5]
        references=baselines(root,w,known_dates)
        for arm in ARMS:
            data=collect(root,w,arm)
            dates=data["day"][::5]
            assert len(dates)==34 and len(np.unique(dates))==34
            np.testing.assert_array_equal(data["day"],np.repeat(dates,5))
            np.testing.assert_array_equal(data["member"],np.tile(np.arange(5),34))
            value=metrics(data["trace"].reshape(34,5,95,3))
            freq=(data["scales"][...,0]<1)&(data["scales"][...,1]>1)
            np.testing.assert_array_equal(dates,known_dates)
            for ref,history in references.items():
                base=metrics(history)
                delta=value-base
                saved=100*(1-value[...,0]/base[...,0])
                water=delta[...,1:]<=[.05+1e-12,0,0]
                date_ok=water.all(axis=(1,2))
                avg=delta.mean(axis=0)
                member_ok=(avg[:,1:]<=[.05+1e-12,0,0]).all(axis=1)
                daily=saved.mean(1)
                lo,hi=np.quantile(daily[ix].mean(1),[.025,.975])
                for m in range(5):
                    member_rows.append(dict(world=w,arm=arm,reference=ref,member=m,saving=saved[:,m].mean(),
                                            nh_delta=avg[m,1],nhmin_delta=avg[m,2],domin_delta=avg[m,3],pass_water=member_ok[m]))
                for i,d in enumerate(dates):
                    rows.append(dict(world=w,arm=arm,reference=ref,day=d,saving=daily[i],ok_members=water[i].all(1).sum(),pass_day=date_ok[i]))
                summary.append(dict(world=w,arm=arm,reference=ref,saving=daily.mean(),lo=lo,hi=hi,
                                    period_members=member_ok.sum(),days=date_ok.sum(),nh_delta=avg[:,1].mean(),
                                    nhmin_delta=avg[:,2].mean(),domin_delta=avg[:,3].mean(),replenish=freq.sum(),
                                    blocks=freq.size,passed=member_ok.all() and daily.mean()>=5 and lo>0))
    df=pd.DataFrame(summary)
    df.to_csv(out/"summary.csv",index=False)
    pd.DataFrame(rows).to_csv(out/"days.csv",index=False)
    pd.DataFrame(member_rows).to_csv(out/"members.csv",index=False)
    print(df.query('reference=="record"').round(3).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
