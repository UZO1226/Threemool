"""Independently align raw records and verify policies, negative controls, and actual timelines."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("previous_audit",HERE.parent/"e473"/"verify.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
PROJECT = "e478_asof_influent"
RAW = Path("/home/jio/사물/Yoo/data/dynamic-modeling-of-wastewater-treatment-process")


def timings(root):
    flow = pd.read_csv(RAW/"train_val_test_online_dataset.csv",sep="\t",usecols=["DATETIME","Q_inf"],parse_dates=["DATETIME"])
    chemistry = pd.read_csv(RAW/"train_val_test_dynamic_influent.csv",sep="\t",skiprows=[1],usecols=["Time","S_NH"])
    flow["grid"] = np.arange(len(flow),dtype=float)*15/1440
    linked = pd.merge_asof(flow,chemistry,left_on="grid",right_on="Time",direction="backward").set_index("DATETIME")
    records = []
    for seed in range(10,15):
        for stage in ("fit","check"):
            with np.load(root/"e416_four_flow_choices"/f"s{seed}"/f"{stage}_raw.npz") as tree:
                for day in np.unique(tree["day"][tree["code"]>0]):
                    i = np.flatnonzero(tree["day"]==day)[0]
                    step = int(14+6*((tree["code"][i]-1)//3))
                    start = pd.Timestamp(str(day))+pd.Timedelta(minutes=12)
                    pair = linked.loc[[start+pd.Timedelta(minutes=15*t) for t in (step-2, step)]]
                    interp = np.interp(pair.grid,chemistry.Time,chemistry.S_NH)
                    np.testing.assert_allclose(tree["sensors"][0,i,[5,9]], [pair.Q_inf.iloc[1]/1000,interp[1]/50],
                                               rtol=1e-7,atol=1e-8)
                    ages = (pair.grid-pair.Time).to_numpy()*1440
                    assert (ages>=0).all()
                    records.append(dict(seed=seed,stage=stage,day=day,step=step,previous=pair.S_NH.iloc[0],
                                        current=pair.S_NH.iloc[1],old_previous=interp[0],old_current=interp[1],
                                        previous_age_min=ages[0],current_age_min=ages[1]))
    return pd.DataFrame(records)


def verify(root, inputs_only):
    measured = timings(root)
    measured.to_csv(HERE/"timing.csv",index=False)
    if inputs_only:
        return
    old.audit.verify(root,PROJECT,HERE,old.METHODS)
    summaries=[]
    for seed in range(10,15):
        base = root/PROJECT/f"s{seed}"
        reference = root/old.PROJECT/f"s{seed}"
        reading = pd.read_csv(base/"readings.csv")
        subset = measured.query("seed==@seed")
        matched = subset.merge(reading,on=["day","step"],suffixes=("_audit","_trained"),validate="many_to_one")
        assert len(matched)==len(subset)
        for k in ("previous","current","old_previous","old_current","previous_age_min","current_age_min"):
            np.testing.assert_allclose(matched[k+"_audit"],matched[k+"_trained"],atol=1e-9,rtol=0)
        for stage in ("fit","check"):
            for method in old.METHODS:
                name = f"{stage}_raw_{method}"
                with np.load(base/(name+"_probs.npz")) as new, np.load(
                        base/f"{stage}_refit_{method}_probs.npz") as twin, np.load(
                        reference/(name+"_probs.npz")) as orig, np.load(base/(name+".npz")) as out, np.load(
                        reference/(name+".npz")) as before:
                    for k in ("day","member","masks","prob"):
                        np.testing.assert_array_equal(new[k],twin[k])
                        if k!="prob" or method=="clock":
                            np.testing.assert_array_equal(new[k],orig[k])
                    if method=="clock":
                        for k in ("mask","trace"):
                            np.testing.assert_array_equal(out[k],before[k])
                    for day in subset.loc[subset.stage==stage,"day"]:
                        use=new["day"]==day
                        p=new["prob"][use]
                        np.testing.assert_array_equal(p,np.tile(p[0],(5,1)))
                        summaries.append(dict(seed=seed,stage=stage,method=method,day=day,
                                              earlier=int(before["mask"][use][0]),asof=int(out["mask"][use][0])))
    pd.DataFrame(summaries).to_csv(HERE/"decisions.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--inputs-only",action="store_true")
    a=p.parse_args()
    verify(a.root,a.inputs_only)
