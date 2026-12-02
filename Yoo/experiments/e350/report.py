"""Report both physical endpoints and local delivery accounting for recovery feedback."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e330"))
from verify_bound import physical

ARMS=("repay","protect","uncapped")
MEASURES=("air","nh","do","mean_nh4")


def cell(root,seed,stage,world, *, arm_files=None):
    cell_path=Path(f"s{seed}")/stage/world
    base_dir=root/"e325_overnight"/cell_path
    with np.load(base_dir/"interleaved.npz") as original, np.load(base_dir/"neutral.npz") as n, \
            np.load(root/"e348_preempt_recovery"/cell_path/"raise.npz") as source:
        baseline,neutral=[np.stack([f[k] for k in ("air","nh4","max_do")],axis=-1) for f in (original,n)]
        day,member,codes=(original[k] for k in ("day","member","code"))
        for data in (source,n):
            np.testing.assert_array_equal(day,data["day"])
            np.testing.assert_array_equal(member,data["member"])
        no_event=source["step"]<0
    rows,ops,subgroups=[],[],[]
    if arm_files is None:
        folder=root/"e350_ammonia_recovery"/cell_path
        arm_files={arm:folder/(arm+".npz") for arm in ARMS}
    for arm,file in arm_files.items():
        with np.load(file) as f:
            for k,v in (("day",day),("member",member),("code",codes)):
                np.testing.assert_array_equal(f[k],v)
            trace,ledger=f["trace"],f["ledger"]
        key=dict(seed=seed,stage=stage,world=world,arm=arm)
        for h,end in (("day",95),("total",120)):
            y,old,b=[physical(p,end) for p in (trace,baseline,neutral)]
            delta=y-b
            change=y-old
            means=delta.mean(axis=0)
            saving=-100*means[0]/b[:,0].mean()
            safe=(means[1:]<=[0,0,.05]).all()
            rows.append(dict(**key,horizon=h,**dict(zip(MEASURES,means)),saving_pct=saving,
                             positive=safe and saving>0,half=safe and saving>=.5,
                             **dict(zip(("vs_original_"+m for m in MEASURES),change.mean(axis=0)))))
            parts=[]
            for name,mask in (("no_event",no_event),("event",~no_event)):
                part=delta[mask].sum(axis=0)/len(day)
                parts.append(part)
                subgroups.append(dict(**key,horizon=h,subgroup=name,episodes=int(mask.sum()),**dict(zip(MEASURES,part)),
                                      **dict(zip(("vs_original_"+m for m in MEASURES),change[mask].sum(axis=0)/len(day)))))
            np.testing.assert_allclose(np.sum(parts,axis=0),means,atol=1e-9,rtol=0)
        sign,base,other,balance=ledger.transpose(2,0,1)
        delivery=np.where(np.isfinite(base),.25*(trace[...,0]-base),0)
        paid=np.maximum(delivery,0).sum(axis=1)
        reclaimed=-np.minimum(delivery,0).sum(axis=1)
        residual=np.nan_to_num(balance[:,-1])
        np.testing.assert_allclose(paid-reclaimed,residual,atol=1e-8,rtol=0)
        ops.append(dict(**key,boost_proposed=int((sign>0).sum()),cut_proposed=int((sign<0).sum()),
                        boost_delivered=int((delivery>0).sum()),cut_delivered=int((delivery<0).sum()),
                        changed_episodes=int((delivery!=0).any(axis=1).sum()),
                        added_m3=paid.mean(),reclaimed_m3=reclaimed.mean(),balance_m3=residual.mean()))
    return rows,ops,subgroups


def run(root):
    rows,ops,parts=[],[],[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                m,a,p=cell(root,seed,stage,world)
                rows.extend(m);ops.extend(a);parts.extend(p)
    frame=pd.DataFrame(rows)
    frame.to_csv(HERE/"metrics.csv",index=False)
    pd.DataFrame(parts).to_csv(HERE/"event_groups.csv",index=False)
    pd.DataFrame(ops).to_csv(HERE/"delivery.csv",index=False)
    seeds=frame.groupby(["arm","seed","stage"])[["positive","half"]].all()
    seeds.to_csv(HERE/"by_seed.csv")
    six=pd.read_csv(HERE.parent/"e330/six_conditions.csv")[["seed","world"]]
    six.merge(frame.query("stage=='fit' and horizon=='total'"),on=["seed","world"],validate="one_to_many").to_csv(
        HERE/"six_conditions.csv",index=False)
    print(frame.groupby(["arm","horizon"])[["positive","half"]].sum())
    print(seeds.groupby(["arm","seed"]).all().groupby("arm").sum())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
