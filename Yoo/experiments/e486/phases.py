"""Partition realized paired path differences on the time axis used by the forecast."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PROJECT="e486_horizon_effect_phases"
SOURCE="e484_guarded_three_hour_cost"


def points(x):
    air,nh,do=x.transpose(2,0,1)
    return np.stack((air*.25,15.*(nh>4),15.*(do>2),nh),axis=-1)


def run(root,seed):
    folder=f"s{seed}"
    src=root/SOURCE/folder
    target=root/PROJECT/folder
    target.mkdir(exist_ok=True,parents=True)
    reference=pd.read_csv(src/"metrics.csv").set_index(["stage","world","method","endpoint"])
    parts,totals=[],[]
    for stage in ("fit","check"):
        for world in ("raw","refit"):
            name=f"{stage}_{world}"
            with np.load(root/"e416_four_flow_choices"/folder/(name+".npz")) as f:
                code=f["code"]
                dates=f["day"]
                members=f["member"]
            methods=("three_hours","one_hour","quarter_hour")
            traces, masks={},{}
            for method in methods:
                with np.load(src/f"{name}_{method}.npz") as f:
                    np.testing.assert_array_equal(f["day"],dates)
                    np.testing.assert_array_equal(f["member"],members)
                    traces[method],masks[method]=f["trace"],f["mask"]
            begin=np.where(code>0,14+6*((code-1)//3),121)[:,None]
            clock=np.arange(120)
            for base in methods[1:]:
                ctx=dict(seed=seed,stage=stage,world=world,comparison=base)
                diff=points(traces["three_hours"])-points(traces[base])
                assert (diff[clock<begin]==0).all()
                real=(traces["three_hours"]!=traces[base]).any(axis=(1,2))
                actions=masks["three_hours"]!=masks[base]
                assert (~real|actions).all() and (~actions|(code>0)).all()
                sums={}
                for end,label in ((95,"day"),(120,"carry")):
                    sub={}
                    regions={"adjust":(clock>=begin)&(clock<begin+4),
                             "recovery":(clock>=begin+4)&(clock<begin+12),
                             "late_day":(clock>=begin+12)&(clock<95),
                             "late_next":(clock>=begin+12)&(clock>=95)}
                    for part,flag in regions.items():
                        value=np.where(flag[:,:end,None],diff[:,:end],0.).sum(1).mean(0)
                        value[3]/=end
                        sub[part]=value
                        parts.append(dict(**ctx,endpoint=label,phase=part,**dict(zip(("air","nh","do","mean_nh4"),value))))
                    combined=sum(sub.values())
                    fields=["air","nh","do","mean_nh4"]
                    left=reference.loc[(stage,world,"three_hours",label),fields].to_numpy(float)
                    right=reference.loc[(stage,world,base,label),fields].to_numpy(float)
                    np.testing.assert_allclose(combined,left-right,rtol=0,atol=1e-8)
                    sums[label]=combined
                    if end==120:
                        prefix=sub["adjust"][0]+sub["recovery"][0]
                totals.append(dict(**ctx,active=int((code>0).sum()),commands=int(actions.sum()),paths=int(real.sum()),
                                   prefix_air=prefix,day_air=sums["day"][0],carry_air=sums["carry"][0]))
    pd.DataFrame(parts).to_csv(target/"phases.csv",index=False)
    pd.DataFrame(totals).to_csv(target/"comparisons.csv",index=False)
    print(seed,"verified both horizons and the realized path partitions",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    a=p.parse_args()
    if a.seed is not None:
        run(a.root,a.seed)
    else:
        for name in ("phases","comparisons"):
            pd.concat([pd.read_csv(a.root/PROJECT/f"s{s}"/f"{name}.csv") for s in range(10,15)]).to_csv(
                HERE/f"{name}.csv",index=False)
