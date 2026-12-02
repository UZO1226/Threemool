"""Score changes in immediate delivery, the next correction, and both operating horizons."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e330"))
from verify_bound import physical

KEYS=("air","nh4","max_do")
MEASURES=("air","nh","do","mean_nh4")


def cell(root,seed,stage,world):
    name=Path(f"s{seed}")/stage/world
    base_dir=root/"e325_overnight"/name
    with np.load(base_dir/"interleaved.npz") as f, np.load(base_dir/"neutral.npz") as n, \
            np.load(root/"e333_command_balance"/name/"original.npz") as a:
        baseline,neutral=[np.stack([d[k] for k in KEYS],axis=-1) for d in (f,n)]
        day,member=f["day"],f["member"]
        cmd=a["commands"]
    rows,episodes=[],[]
    for arm in ("raise","lower"):
        with np.load(root/"e348_preempt_recovery"/name/(arm+".npz")) as f:
            trace,request,steps=f["trace"],f["requested"],f["step"]
            np.testing.assert_array_equal(day,f["day"])
            np.testing.assert_array_equal(member,f["member"])
        key=dict(seed=seed,stage=stage,world=world,arm=arm)
        for h,end in (("day",95),("total",120)):
            value,old,base=[physical(x,end) for x in (trace,baseline,neutral)]
            delta=(value-base).mean(axis=0)
            shift=(value-old).mean(axis=0)
            pct=-100*delta[0]/base[:,0].mean()
            safe=(delta[1:]<=[0,0,.05]).all()
            rows.append(dict(**key,horizon=h,**dict(zip(MEASURES,delta)),saving_pct=pct,
                             positive=safe and pct>0,half=safe and pct>=.5,
                             **dict(zip(("vs_original_"+m for m in MEASURES),shift))))
        for i in np.flatnonzero(steps>=0):
            t=steps[i]
            air=.25*(trace[i,:,0]-baseline[i,:,0])
            change=trace[i,t+1]-baseline[i,t+1]
            correction=trace[i,t+1,0]-request[i,t+1]
            previous=cmd[i,t+1,2]-cmd[i,t+1,1]
            next_proposal_change=.25*(request[i,t+1]-cmd[i,t+1,1])
            next_correction_change=.25*(correction-previous)
            np.testing.assert_allclose(next_proposal_change + next_correction_change, air[t+1], rtol=0, atol=1e-9)
            assert previous>1e-6
            np.testing.assert_allclose(air[:t].sum(),0,atol=1e-9)
            episodes.append(dict(**key,day=day[i],member=member[i],step=t,request_change=request[i,t]-cmd[i,t,1],
                                 immediate_m3=air[t],next_air_m3=air[t+1],next_nh4=change[1],next_max_do=change[2],
                                 original_correction_m3=previous*.25,next_correction_m3=correction*.25,
                                 next_proposal_change_m3=next_proposal_change,
                                 next_correction_change_m3=next_correction_change,remaining_m3=air[t+1:].sum(),
                                 total_m3=air.sum()))
    return rows,episodes


def run(root):
    rows,detail=[],[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                a,b=cell(root,seed,stage,world)
                rows.extend(a);detail.extend(b)
    frame=pd.DataFrame(rows)
    episodes=pd.DataFrame(detail)
    keys=["seed","stage","world"]
    reference=pd.read_csv(HERE.parent/"e347/conditions.csv").query("period=='first_90'").set_index(keys)
    for arm in ("raise","lower"):
        events=episodes[episodes.arm==arm].groupby(keys)
        np.testing.assert_array_equal(events.size().reindex(reference.index,fill_value=0),reference.onset_episodes)
        per=frame.query("arm==@arm and horizon=='total'").set_index(keys)
        np.testing.assert_allclose(events.total_m3.sum().reindex(per.index,fill_value=0)/60,per.vs_original_air,atol=1e-8,rtol=0)
    frame.to_csv(HERE/"metrics.csv",index=False)
    episodes.to_csv(HERE/"events.csv",index=False)
    frame.groupby(["arm","seed","stage"])[["positive","half"]].all().to_csv(HERE/"by_seed.csv")
    six=pd.read_csv(HERE.parent/"e330/six_conditions.csv")[["seed","world"]]
    six.merge(frame.query("stage=='fit' and horizon=='total'"),on=["seed","world"],validate="one_to_many").to_csv(
        HERE/"six_conditions.csv",index=False)
    print(frame.groupby(["arm","horizon"])[["positive","half"]].sum())
    for arm,g in episodes.groupby("arm"):
        more=g[g.immediate_m3>0]
        print(arm,len(g),len(more),int((more.next_correction_change_m3<0).sum()),int((more.total_m3<0).sum()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
