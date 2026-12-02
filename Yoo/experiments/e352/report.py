"""Verify first action divergences and report crossed recovery-feedback outcomes."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("recovery_report",HERE.parent/"e350/report.py")
scoring=importlib.util.module_from_spec(spec)
spec.loader.exec_module(scoring)
NAMES=("one_proposal","one_delivered","three_proposal","three_delivered")


def check_first(root,cell,files):
    with np.load(files["one_proposal"]) as ref, np.load(root/"e351_recovery_authority"/cell/"candidates.npz") as f:
        base_path=ref["trace"]
        day,member=ref["day"],ref["member"]
        for key in ("day","member","code"):
            np.testing.assert_array_equal(f[key],ref[key])
        _,base,raw,target=f["samples"].transpose(2,0,1)
    post=np.isfinite(base)
    measured=base_path[:,:,1].astype(np.float32).astype(float)
    nh=np.roll(measured,1,axis=1)
    prev=np.roll(measured,2,axis=1)
    oxygen=np.roll(base_path[:,:,2].astype(np.float32),1,axis=1)
    outcomes=[]
    for name in NAMES[1:]:
        steps=3 if name.startswith("three") else 1
        allowed=post & (oxygen<=2.) & (np.maximum(nh,nh+steps*(nh-prev))>=4.)
        supply=target if name.endswith("delivered") else raw
        expected=np.where(allowed,np.maximum(base,supply),base_path[...,0])
        differs=expected!=base_path[...,0]
        with np.load(files[name]) as f:
            physical=f["trace"]
        for i in range(len(day)):
            where=np.flatnonzero(differs[i])
            begin=where[0] if len(where) else 120
            np.testing.assert_array_equal(physical[i,:begin],base_path[i,:begin])
            if begin<120:
                np.testing.assert_array_equal(physical[i,begin,0],expected[i,begin])
            outcomes.append(dict(arm=name,day=day[i],member=member[i],first_changed=begin if begin<120 else -1))
    return outcomes


def run(root):
    outcomes,activity,parts,divergences=[],[],[],[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                cell=Path(f"s{seed}")/stage/world
                files={n:root/"e352_delivered_ammonia_lead"/cell/(n+".npz") for n in NAMES[1:]}
                files["one_proposal"]=root/"e350_ammonia_recovery"/cell/"repay.npz"
                m,o,p=scoring.cell(root,seed,stage,world,arm_files=files)
                outcomes.extend(m);activity.extend(o);parts.extend(p)
                for event in check_first(root,cell,files):
                    divergences.append(dict(seed=seed,stage=stage,world=world,**event))
    frame=pd.DataFrame(outcomes)
    old=pd.read_csv(HERE.parent/"e350/metrics.csv").query("arm=='repay'")
    base=frame.query("arm=='one_proposal'").merge(old,on=["seed","stage","world","horizon"],validate="one_to_one")
    assert len(base)==40
    for k in (*scoring.MEASURES,"saving_pct"):
        np.testing.assert_allclose(base[k+"_x"],base[k+"_y"],atol=1e-8,rtol=0)
    frame.to_csv(HERE/"metrics.csv",index=False)
    pd.DataFrame(activity).to_csv(HERE/"delivery.csv",index=False)
    pd.DataFrame(parts).to_csv(HERE/"event_groups.csv",index=False)
    pd.DataFrame(divergences).to_csv(root/"e352_delivered_ammonia_lead"/"first_changes.csv",index=False)
    effects=[]
    for key,g in frame.groupby(["seed","stage","world","horizon"]):
        y=g.set_index("arm")[list(scoring.MEASURES)]
        one=y.loc["one_delivered"]-y.loc["one_proposal"]
        three=y.loc["three_delivered"]-y.loc["three_proposal"]
        short=y.loc["three_proposal"]-y.loc["one_proposal"]
        long=y.loc["three_delivered"]-y.loc["one_delivered"]
        np.testing.assert_allclose(three-one,long-short,atol=1e-9,rtol=0)
        for name,v in (("reference_at_one",one),("reference_at_three",three),
                       ("lead_at_proposal",short),("lead_at_delivered",long),("interaction",three-one)):
            effects.append(dict(zip(("seed","stage","world","horizon"),key),effect=name,**v.to_dict()))
    pd.DataFrame(effects).to_csv(HERE/"contrasts.csv",index=False)
    seeds=frame.groupby(["arm","seed","stage"])[["positive","half"]].all()
    seeds.to_csv(HERE/"by_seed.csv")
    print(frame.groupby(["arm","horizon"])[["positive","half"]].sum())
    print(seeds.groupby(["arm","seed"]).all().groupby("arm").sum())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
