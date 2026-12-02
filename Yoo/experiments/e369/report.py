"""Measure full-episode outcomes and post-release flow at the same activation count."""
import argparse
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e365"))
import sensor_rule as s

PROJECT="e369_timed_recovery"


def run(root):
    metrics,parts=[],[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            full=s.load(root,seed,stage)
            timed_paths=full.paths.copy()
            forecast=np.zeros_like(full.active)
            given=np.zeros_like(full.active)
            for w,world in enumerate(s.WORLDS):
                cell=Path(f"s{seed}")/stage/world
                with np.load(root/PROJECT/cell/"timed.npz") as f:
                    np.testing.assert_array_equal(f["day"],full.day)
                    np.testing.assert_array_equal(f["member"],np.tile(np.arange(5),12))
                    timed_paths[w,1]=f["trace"]
                    codes=f["code"]
                with np.load(root/"e368_project_recovery"/cell/"projection.npz") as f:
                    forecast[w]=f["selected"]
                    np.testing.assert_array_equal(f["code"],codes)
                    np.testing.assert_array_equal(f["day"],full.day)
                rows=np.flatnonzero(codes>0)
                start=6*((codes[rows]-1)//3)+12
                idx=start[:,None]+np.arange(6)
                delta=s.physical(timed_paths[w,1,rows[:,None],idx],6)-s.physical(full.paths[w,0,rows[:,None],idx],6)
                joint=(delta[:,0]<0)&(delta[:,1:]<=[0,0,.05]).all(axis=1)
                given[w,rows]=joint
                for duration,paths in (("latched",full.paths),("timed",timed_paths)):
                    total=s.physical(paths[w,1,rows],120)-s.physical(paths[w,0,rows],120)
                    for arm,use in (("forecast",forecast[w,rows]),("given_90min",joint),("on",np.ones(len(rows),bool))):
                        for j,i in enumerate(rows):
                            parts.append(dict(seed=seed,stage=stage,world=world,day=full.day[i],member=i%5,
                                duration=duration,arm=arm,on=use[j],early_pass=joint[j],lost_air=total[j,0]>=0,
                                **{"first_"+k:z for k,z in zip(s.MEASURES[:3],delta[j,:3])},
                                **{"tail_"+k:z for k,z in zip(s.MEASURES[:3],total[j,:3]-delta[j,:3])}))
            # Costs before PI activation are identical, including inactive dates.
            timed_delta=np.stack([np.stack([s.physical(pair[1],end)-s.physical(pair[0],end)
                                            for end in s.ENDS],axis=1) for pair in timed_paths])
            timed=replace(full,paths=timed_paths,delta=timed_delta)
            for duration,data in (("latched",full),("timed",timed)):
                for name,picks in (("forecast",forecast),("given_90min",given)):
                    batch=[]
                    s.evaluate(data,picks,seed,stage,batch)
                    for record in batch:
                        arm=record["arm"]
                        if arm in ("on","off") and name!="forecast":
                            continue
                        record["duration"]=duration
                        record["arm"]=name if arm=="rule" else name+"_matched" if arm=="matched" else arm
                        metrics.append(record)
    metrics=pd.DataFrame(metrics)
    old=pd.read_csv(HERE.parent/"e368/metrics.csv")
    joined=metrics.query("duration=='latched'").merge(old,on=["seed","stage","world","arm","end"],validate="one_to_one")
    assert len(joined)==len(old)==240
    for k in (*s.MEASURES,"saving_pct","on","half"):
        np.testing.assert_allclose(joined[k+"_x"],joined[k+"_y"],rtol=0,atol=1e-8)
    events=pd.DataFrame(parts)
    cohort=events[events.on].groupby(["duration","arm"]).agg(
        selected=("on","sum"),passed_90=("early_pass","sum"),first_air=("first_air","mean"),
        tail_air=("tail_air","mean"),tail_nh=("tail_nh","mean"),tail_do=("tail_do","mean")).reset_index()
    lost=events[events.on&events.early_pass].groupby(["duration","arm"]).lost_air.sum()
    cohort["lost_after_90"]=[lost.get((r.duration,r.arm),0) for r in cohort.itertuples()]
    metrics.to_csv(HERE/"metrics.csv",index=False)
    cohort.to_csv(HERE/"response.csv",index=False)
    seeds=metrics.groupby(["duration","arm","seed","stage"])[["positive","half"]].all()
    seeds.to_csv(HERE/"by_seed.csv")
    events.to_csv(root/PROJECT/"events.csv",index=False)
    print(metrics.query("end==120").groupby(["duration","arm"])[["positive","half"]].sum())
    print(seeds.groupby(["duration","arm","seed"]).half.all().groupby(["duration","arm"]).sum())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    run(parser.parse_args().root)
