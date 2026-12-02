"""Pair the four pulse and recovery conditions within each simulated episode."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e330"))
from verify_bound import physical

MEASURES=("air","nh","do","mean_nh4")
PROJECT="e363_recovery_only"


def read_cell(root,cell):
    sources=(
        ("neutral","e325_overnight","neutral"),
        ("pulse","e325_overnight","interleaved"),
        ("recovery",PROJECT,"recovery"),
        ("combined","e358_bounded_ammonia_pi","both"),
    )
    traces={}
    for arm,project,name in sources:
        with np.load(root/project/cell/(name+".npz")) as f:
            if arm=="neutral":
                day,member=f["day"],f["member"]
            else:
                np.testing.assert_array_equal(f["day"],day)
                np.testing.assert_array_equal(f["member"],member)
            if arm=="pulse":
                codes=f["code"]
            if arm in ("recovery","combined"):
                np.testing.assert_array_equal(f["code"],codes)
            traces[arm]=f["trace"] if "trace" in f else np.stack([f[k] for k in ("air","nh4","max_do")],axis=-1)
    return day,member,traces


def score(root):
    metrics,contrasts=[],[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                day,member,traces=read_cell(root,Path(f"s{seed}")/stage/world)
                for horizon,end in (("day",95),("total",120)):
                    key=dict(seed=seed,stage=stage,world=world,horizon=horizon)
                    costs={arm:physical(trace,end) for arm,trace in traces.items()}
                    neutral=costs["neutral"]
                    for arm,cost in costs.items():
                        delta=(cost-neutral).mean(axis=0)
                        saving=-100*delta[0]/neutral[:,0].mean()
                        safe=(delta[1:]<=[0,0,.05]).all()
                        metrics.append(dict(**key,arm=arm,**dict(zip(MEASURES,delta)),saving_pct=saving,
                                            safe=safe,positive=safe and saving>0,half=safe and saving>=.5))
                    effects={"PI_after_pulse":costs["combined"]-costs["pulse"],
                             "PI_alone":costs["recovery"]-neutral,
                             "pulse_before_PI":costs["combined"]-costs["recovery"],
                             "pulse_alone":costs["pulse"]-neutral}
                    effects["interaction"]=effects["PI_after_pulse"]-effects["PI_alone"]
                    np.testing.assert_allclose(effects["interaction"],effects["pulse_before_PI"]-effects["pulse_alone"],
                                               rtol=0,atol=1e-8)
                    for effect,delta in effects.items():
                        contrasts.append(dict(**key,effect=effect,**dict(zip(MEASURES,delta.mean(0)))))
    table=pd.DataFrame(metrics)
    old=pd.read_csv(HERE.parent/"e358/metrics.csv").query("arm in ('original','both')").copy()
    old["arm"]=old.arm.map({"original":"pulse","both":"combined"})
    merged=old.merge(table,on=["seed","stage","world","arm","horizon"],validate="one_to_one")
    assert len(merged)==80
    for k in (*MEASURES,"saving_pct","positive","half"):
        np.testing.assert_allclose(merged[k+"_x"],merged[k+"_y"],rtol=0,atol=1e-8)
    six=pd.read_csv(HERE.parent/"e330/six_conditions.csv")[["seed","world"]].merge(
        table.query("horizon=='total' and stage=='fit'"),on=["seed","world"],validate="one_to_many")
    seeds=table.groupby(["arm","seed","stage"])[["positive","half"]].all()
    table.to_csv(HERE/"metrics.csv",index=False)
    pd.DataFrame(contrasts).to_csv(HERE/"contrasts.csv",index=False)
    six.to_csv(HERE/"six_conditions.csv",index=False)
    seeds.to_csv(HERE/"by_seed.csv")
    print(table.groupby(["arm","horizon"])[["positive","half"]].sum())
    print(seeds.groupby(["arm","seed"]).half.all().groupby("arm").sum())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    score(parser.parse_args().root)
