"""Evaluate full-episode costs and the matched original savings-loss subgroup."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e330"))
from verify_bound import physical

PROJECT="e358_bounded_ammonia_pi"
ARMS=("original","both","cut","raise")
MEASURES=("air","nh","do","mean_nh4")


def cell(root,seed,stage,world,events, *, arm_files=None):
    key=dict(seed=seed,stage=stage,world=world)
    cell_path=Path(f"s{seed}")/stage/world
    archive=root/"e325_overnight"/cell_path
    with np.load(archive/"interleaved.npz") as f, np.load(archive/"neutral.npz") as n:
        day,member,codes=(f[k] for k in ("day","member","code"))
        for k in ("day","member"):
            np.testing.assert_array_equal(f[k],n[k])
        original,neutral=[np.stack([g[k] for k in ("air","nh4","max_do")],axis=-1) for g in (f,n)]
    groups=events.query("seed==@seed and stage==@stage and world==@world").set_index(["day","member"])
    ix=pd.MultiIndex.from_arrays([day,member],names=["day","member"])
    np.testing.assert_array_equal(ix.isin(groups.index),codes>0)
    loss=ix.isin(groups.index[(groups.crossed)&(groups.final_saving<=0.)])
    metrics,operations,subgroups,responses=[],[],[],[]
    if arm_files is None:
        arm_files={arm:root/PROJECT/cell_path/(arm+".npz") for arm in ARMS[1:]}
    for arm in ("original", *arm_files):
        trace=original
        if arm!="original":
            with np.load(arm_files[arm]) as f:
                for k,v in (("day",day),("member",member),("code",codes)):
                    np.testing.assert_array_equal(f[k],v)
                trace,audit=f["trace"],f["audit"]
            base,goal,other=audit.transpose(2,0,1)
            active=np.isfinite(base)
            change=np.where(active,trace[:,:,0]-base,0.)
            operations.append(dict(**key,arm=arm,eligible=int(active.sum()),up=int((change>0).sum()),
                down=int((change<0).sum()),paths_changed=int((change!=0).any(axis=1).sum()),
                local_up_m3=.25*np.maximum(change,0).sum()/len(day),
                local_down_m3=-.25*np.minimum(change,0).sum()/len(day)))
        for horizon,stop in (("day",95),("total",120)):
            if arm != "original":
                local = .25 * change[:,:stop].sum(axis=1)
                same_state_base = np.where(active, base, original[:,:,0])
                response = .25 * (same_state_base[:,:stop]-original[:,:stop,0]).sum(axis=1)
                net = .25 * (trace[:,:stop,0]-original[:,:stop,0]).sum(axis=1)
                np.testing.assert_allclose(local+response, net, atol=1e-8, rtol=0)
                responses.append(dict(**key,arm=arm,horizon=horizon,local=local.mean(),
                                      response=response.mean(),net=net.mean()))
            b=physical(neutral,stop)
            delta=physical(trace,stop)-b
            means=delta.mean(axis=0)
            saving=-100*means[0]/b[:,0].mean()
            safe=(means[1:]<=[0.,0.,.05]).all()
            metrics.append(dict(**key,arm=arm,horizon=horizon,**dict(zip(MEASURES,means)),saving_pct=saving,
                                positive=safe and saving>0,half=safe and saving>=.5))
            parts=[]
            for name,mask in (("original_final_loss",loss),("other",~loss)):
                v=delta[mask].sum(axis=0)/len(day)
                parts.append(v)
                subgroups.append(dict(**key,arm=arm,horizon=horizon,group=name,paths=int(mask.sum()),
                    air_saved_paths=int((delta[mask,0]<0.).sum()),**dict(zip(MEASURES,v))))
            np.testing.assert_allclose(sum(parts),means,atol=1e-8,rtol=0)
    return metrics,operations,subgroups,responses


def run(root):
    events=pd.read_csv(root/"e357_savings_crossings"/"events.csv")
    tables=([],[],[],[])
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                for target,rows in zip(tables,cell(root,seed,stage,world,events)):
                    target.extend(rows)
    metrics,activity,subgroups,responses=map(pd.DataFrame,tables)
    loss=subgroups.query("arm=='original' and group=='original_final_loss' and horizon=='total'")
    assert loss.paths.sum()==305 and loss.air_saved_paths.sum()==0
    ref=pd.read_csv(HERE.parent/"e354/metrics.csv").query("arm=='original'")
    both=metrics.query("arm=='original'").merge(ref,on=["seed","stage","world","arm","horizon"],validate="one_to_one")
    assert len(both)==40
    for k in (*MEASURES,"saving_pct"):
        np.testing.assert_allclose(both[k+"_x"],both[k+"_y"],atol=1e-8,rtol=0)
    seeds=metrics.groupby(["arm","seed","stage"])[["positive","half"]].all().reset_index()
    six=pd.read_csv(HERE.parent/"e330/six_conditions.csv")[["seed","world"]].merge(
        metrics.query("stage=='fit' and horizon=='total'"),on=["seed","world"],validate="one_to_many")
    for name,frame in (("metrics",metrics),("by_seed",seeds),("activity",activity),("groups",subgroups),("six_conditions",six),("response",responses)):
        frame.to_csv(HERE/(name+".csv"),index=False)
    print(metrics.groupby(["arm","horizon"])[["positive","half"]].sum())
    print(seeds.groupby(["arm","seed"]).half.all().groupby("arm").sum())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
