"""Distinguish erasing a selected oxygen excursion from improving the whole recovery."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("pi_score",HERE.parent/"e358/report.py")
scoring=importlib.util.module_from_spec(spec)
spec.loader.exec_module(scoring)
NAMES=("one","four","twelve","all")


def cell(root,seed,stage,world):
    sub=Path(f"s{seed}")/stage/world
    with np.load(root/"e358_bounded_ammonia_pi"/sub/"both.npz") as p, \
            np.load(root/"e325_overnight"/sub/"interleaved.npz") as o:
        primary=p["trace"]
        day,member,codes=(p[k] for k in ("day","member","code"))
        old=np.stack([o[k] for k in ("air","nh4","max_do")],axis=-1)
        base_flow=p["audit"][:,:,0]
    reference_events=(primary[:,:,2]>2.) & (old[:,:,2]<=2.)
    events=np.where(reference_events.any(axis=1),reference_events.argmax(axis=1),-1)
    files={"both":root/"e358_bounded_ammonia_pi"/sub/"both.npz"}
    rows=[]
    for name in NAMES:
        path=root/"e360_do_rollback"/sub/(name+".npz")
        files[name]=path
        with np.load(path) as f:
            trace=f["trace"]
            np.testing.assert_array_equal(f["event"],events)
            begins=f["begin"]
        for i in np.flatnonzero(events>=0):
            t=events[i]
            diff=np.flatnonzero(primary[i,:,0]!=old[i,:,0])
            assert len(diff) and diff[0]<=t
            b=begins[i]
            cutoff=6*((int(codes[i])-1)//3)+12
            extra=(trace[i,:,2]>2.) & (old[i,:,2]<=2.)
            avoided=trace[i,t,2]<=2.
            if name=="all":
                assert avoided
            do_delta=15*((trace[i,:,2]>2.).sum()-(primary[i,:,2]>2.).sum())
            rows.append(dict(seed=seed,stage=stage,world=world,day=day[i],member=member[i],arm=name,step=t,
                recovery_step=t-cutoff,after_first_changed_steps=t-diff[0],entry=primary[i,t-1,2]<=2.,
                old_above_pre=old[i,t-1,2]>2.,span=t-b+1,
                original_changes_in_span=int((base_flow[i,b:t+1]!=primary[i,b:t+1,0]).sum()),
                do_original=old[i,t,2],do_pi=primary[i,t,2],do_after=trace[i,t,2],avoided=avoided,
                prior_extra=extra[:t].any(),later_extra=extra[t+1:].any(),no_extra=not extra.any(),
                total_do_change=do_delta,total_nh_change=15*((trace[i,:,1]>4.).sum()-(primary[i,:,1]>4.).sum()),
                total_air_change=.25*(trace[i,:,0]-primary[i,:,0]).sum()))
    return files, rows


def run(root):
    events=pd.read_csv(root/"e357_savings_crossings/events.csv")
    rows,metrics=[],[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                files,r=cell(root,seed,stage,world)
                rows.extend(r)
                metrics.extend(scoring.cell(root,seed,stage,world,events,arm_files=files)[0])
    data=pd.DataFrame(rows)
    metrics=pd.DataFrame(metrics)
    assert len(data.drop_duplicates(["seed","stage","world","day","member","arm"]))==len(data)
    assert (data.groupby("arm").size()==len(data)//4).all()
    summary=data.groupby("arm").agg(events=("avoided","size"),avoided=("avoided","sum"),
                                     no_extra=("no_extra","sum"),mean_do_minutes=("total_do_change","mean"),
                                     mean_air_m3=("total_air_change","mean"))
    for arm,frame in data[data.avoided].groupby("arm"):
        summary.loc[arm,"avoided_with_later_extra"]=frame.later_extra.sum()
        summary.loc[arm,"avoided_with_earlier_extra"]=frame.prior_extra.sum()
    baseline=pd.read_csv(HERE.parent/"e358/metrics.csv")
    paired=metrics.merge(baseline,on=["seed","stage","world","arm","horizon"],validate="one_to_one")
    assert len(paired)==80
    for k in (*scoring.MEASURES,"saving_pct"):
        np.testing.assert_allclose(paired[k+"_x"],paired[k+"_y"],atol=1e-8,rtol=0)
    seeds=metrics.groupby(["arm","seed","stage"])[["positive","half"]].all()
    data.to_csv(root/"e360_do_rollback/events.csv",index=False)
    metrics.to_csv(HERE/"metrics.csv",index=False)
    seeds.to_csv(HERE/"by_seed.csv")
    summary.to_csv(HERE/"event_summary.csv")
    print(summary.to_string())
    print(seeds.groupby(["arm","seed"]).half.all().groupby("arm").sum())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
