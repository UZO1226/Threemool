"""Compare the two pulse halves' interaction under live and fixed post-window proposals."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from phase_air import run as phase_report

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("pulse_halves_report",HERE.parent/"e344/report.py")
halves=importlib.util.module_from_spec(spec)
spec.loader.exec_module(halves)
contrasts,physical,MEASURES=halves.contrasts,halves.physical,halves.MEASURES


def analyze(root, seed, stage, world):
    cell=Path(f"s{seed}")/stage/world
    with np.load(root/"e325_overnight"/cell/"neutral.npz") as n:
        day,member=n["day"],n["member"]
        neutral=np.stack([n[k] for k in ("air","nh4","max_do")], axis=-1)
    arm_paths=[neutral]
    actions=[]
    for arm in ("first","second","both"):
        with np.load(root/"e346_fixed_actor"/cell/(arm+".npz")) as data:
            np.testing.assert_array_equal(data["day"],day)
            np.testing.assert_array_equal(data["member"],member)
            path,changed,codes=[data[k] for k in ("trace","changes","code")]
        arm_paths.append(path)
        end=6*((codes-1)//3)+12
        post=(codes[:,None]>0) & (np.arange(120)>=end[:,None])
        actions.append(dict(seed=seed,stage=stage,world=world,arm=arm,post_steps=int(post.sum()),
                            changed_proposals=int(changed.sum()),
                            changed_delivery=int(((path[...,0]!=neutral[...,0]) & post).sum())))
    effects,metrics=[],[]
    for name,end in (("day",95),("total",120)):
        key=dict(seed=seed,stage=stage,world=world,horizon=name)
        y=np.stack([physical(p,end) for p in arm_paths])
        volume=y[0,:,0].mean()
        for arm,delta in zip(("neutral","first","second","both"),(y-y[0]).mean(axis=1)):
            safe=(delta[1:]<=[0,0,.05]).all()
            saving=-100*delta[0]/volume
            metrics.append(dict(**key,arm=arm,**dict(zip(MEASURES,delta)),saving_pct=saving,
                                positive=safe and saving>0,half=safe and saving>=.5))
        for effect,delta in contrasts(y).items():
            effects.append(dict(**key,effect=effect,**dict(zip(MEASURES,delta.mean(axis=0)))))
    return actions,effects,metrics


def report(root):
    ops,contr,metrics=[],[],[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                o,c,m=analyze(root,seed,stage,world)
                ops+=o
                contr+=c
                metrics+=m
    pd.DataFrame(ops).to_csv(HERE/"actions.csv",index=False)
    fixed=pd.DataFrame(contr)
    live=pd.read_csv(HERE.parent/"e344/contrasts.csv")
    keys=["seed","stage","world","horizon","effect"]
    paired=live.merge(fixed,on=keys,suffixes=("_live","_fixed"),validate="one_to_one")
    assert len(paired)==200
    for m in MEASURES:
        paired[m+"_live_minus_fixed"]=paired[m+"_live"]-paired[m+"_fixed"]
    paired.to_csv(HERE/"contrasts.csv",index=False)
    fixed=pd.DataFrame(metrics)
    fixed.to_csv(HERE/"metrics.csv",index=False)
    old=pd.read_csv(HERE.parent/"e344/six_conditions.csv")
    keys=["seed","stage","world","horizon","arm"]
    old.merge(fixed,on=keys,suffixes=("_live","_fixed"),validate="one_to_one").to_csv(HERE/"six_conditions.csv",index=False)
    total=paired.query("horizon=='total' and effect=='interaction'")
    print(total[["air_live","air_fixed","nh_live","nh_fixed"]].describe().loc[["min","50%","max"]])
    print(total.query("stage=='fit' and ((seed==10 and world=='refit') or (seed==14 and world=='raw'))").to_string(index=False))
    phase_report(root)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    report(p.parse_args().root)
