"""Pair low and high 60-minute commands while preserving their reached first state."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from e545 import replan as rp

PROJECT = "e554_paired_sixty_effect"
FIELDS = ["air","nh","do","mean_nh"]


def signed(values):
    return np.sign(np.where(abs(values)>1e-8,values,0.))


def compare(root,study,seed,stage,world,logs):
    case,menu,_ = rp.available.add_direction(root,study,seed,stage,world)
    days,members,codes = case[:3]
    active = logs.query("stage==@stage and world==@world").set_index(["day","member"])
    keys = list(zip(days,members))
    assert active.index.is_unique and set(active.index)<=set(keys)
    base = active.reindex(keys,fill_value=0)
    rows = np.arange(len(days))
    arm = base.plan.to_numpy(int)//9
    t = np.where(codes,16+6*((codes-1)//3),1)
    neutral = case[6]
    records = []
    for flag in range(3):
        traces = [case[5][menu[9*arm+3*direction+flag,rows],rows] for direction in (1,2)]
        low,high = traces
        delta = high-low
        np.testing.assert_array_equal(delta[np.arange(120)<t[:,None]],0.)
        direct = delta[rows,t,0]*.25
        short = high[rows,t,1:].astype(np.float32).astype(float)-low[rows,t,1:].astype(np.float32).astype(float)
        result = pd.DataFrame(dict(seed=seed,stage=stage,world=world,day=days,member=members,last=flag,
                                   supported=[k in active.index for k in keys],arm=arm,air15=direct,
                                   nh15=short[:,0],do15=short[:,1],first_air=low[rows,t-1,0],
                                   pre_nh=low[rows,t-1,1],pre_do=low[rows,t-1,2],
                                   later_changed=np.any(delta!=0,axis=(1,2))))
        for end in (95,120):
            measures = rp.first.measure(high[:,:end])-rp.first.measure(low[:,:end])
            for i,k in enumerate(FIELDS):
                result[f"{k}{end}"] = measures[:,i]
            np.testing.assert_allclose(measures[:,0],delta[:,:end,0].sum(1)*.25,rtol=0,atol=1e-8)
            for i,cut in ((1,4),(2,2)):
                diff = np.sum(high[:,:end,i]>cut,axis=1)-np.sum(low[:,:end,i]>cut,axis=1)
                np.testing.assert_array_equal(15*diff,measures[:,i])
            independent = case[4][rows,menu[9*arm+6+flag,rows],int(end==120)]-case[4][rows,menu[9*arm+3+flag,rows],int(end==120)]
            recovered = independent*len(rows)
            recovered[:,0] *= rp.first.measure(neutral[:,:end])[:,0].mean()/100
            np.testing.assert_allclose(recovered,measures,rtol=0,atol=1e-8)
        result["overnight_air"] = delta[:,95:,0].sum(1)*.25
        np.testing.assert_allclose(result.air120-result.air95,result.overnight_air,rtol=0,atol=1e-8)
        records.append(result)
    return pd.concat(records,ignore_index=True)


def summarize(d):
    sums = []
    for (seed,stage,world,flag),g in d.groupby(["seed","stage","world","last"]):
        changed = signed(g.air15)!=0
        k = g[changed]
        row = dict(seed=seed,stage=stage,world=world,last=flag,recipients=len(g),supported=int(g.supported.sum()),
                   changed=len(k),flow_positive=int((k.air15>0).sum()),
                   same_flow_other_path=int((~changed & g.later_changed).sum()))
        for name,a,b in (("air_15_total","air15","air120"),("air_day_total","air95","air120"),
                         ("nh_15_total","nh15","nh120"),("do_15_total","do15","do120")):
            rel = signed(k[a])*signed(k[b])
            for v,word in ((-1,"opposite"),(0,"tie"),(1,"same")):
                row[f"{name}_{word}"] = int((rel==v).sum())
        row["nh15_tied_late_diff"] = int(((signed(k.nh15)==0)&(k.nh120!=0)).sum())
        row["nh15_diff_late_tied"] = int(((signed(k.nh15)!=0)&(k.nh120==0)).sum())
        row["nh_both_tied"] = int(((signed(k.nh15)==0)&(k.nh120==0)).sum())
        sums.append(row)
    return pd.DataFrame(sums)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    a = p.parse_args()
    root = a.root/PROJECT
    if a.seed is not None:
        s = a.seed
        study = rp.first.pi.HistoricalStudy(s,a.root/rp.first.PROJECT)
        logs = pd.read_csv(HERE.parent/"e545"/"decisions.csv").query("seed==@s")
        data = pd.concat([compare(a.root,study,s,stage,w,logs) for stage in ("fit","check") for w in rp.WORLDS])
        dest = root/f"s{s}"
        dest.mkdir(parents=True,exist_ok=True)
        data.to_csv(dest/"pairs.csv",index=False)
        summarize(data).to_csv(dest/"summary.csv",index=False)
    else:
        summary = pd.concat([pd.read_csv(root/f"s{s}"/"summary.csv") for s in range(10,15)])
        summary.to_csv(HERE/"summary.csv",index=False)
