"""Score attached water checks and compare forecast vetoes with paired plant outcomes."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("pi_report",HERE.parent/"e358/report.py")
scoring=importlib.util.module_from_spec(spec)
spec.loader.exec_module(scoring)


def flags(values):
    n0,o0,n1,o1=values.T
    return np.stack(((n1>4.)&(n0<=4.),(o1>2.)&(o0<=2.),n1>n0+.05),axis=1)


def comparisons(path, mode, key):
    with np.load(path) as f:
        details=f["quality"]
        tested=np.isfinite(details[...,0])
        rows=details[tested]
        predicted,actual=(flags(rows[:,start:start+4]) for start in (0,4))
        pred_reject,actual_reject=predicted.any(axis=1),actual.any(axis=1)
        rejected=pred_reject if mode=="forecast" else actual_reject
        change=(f["trace"][...,0]-f["audit"][...,0])[tested]
        np.testing.assert_array_equal(change==0.,rejected)
    return dict(**key,arm=mode,tested=len(rows),rejected=int(rejected.sum()),
                both_reject=int((pred_reject&actual_reject).sum()),both_accept=int((~pred_reject&~actual_reject).sum()),
                false_reject=int((pred_reject&~actual_reject).sum()),false_accept=int((~pred_reject&actual_reject).sum()),
                actual_nh=int(actual[:,0].sum()),actual_do=int(actual[:,1].sum()),actual_mean=int(actual[:,2].sum()))


def run(root):
    e=pd.read_csv(root/"e357_savings_crossings/events.csv")
    tables=([],[],[],[])
    counts=[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                cell=Path(f"s{seed}")/stage/world
                files={"both":root/"e358_bounded_ammonia_pi"/cell/"both.npz"}
                for mode in ("forecast","exact"):
                    files[mode]=root/"e359_one_step_pi"/cell/(mode+".npz")
                    counts.append(comparisons(files[mode],mode,dict(seed=seed,stage=stage,world=world)))
                for dest,rows in zip(tables,scoring.cell(root,seed,stage,world,e,arm_files=files)):
                    dest.extend(rows)
    metrics,activity,groups,response=map(pd.DataFrame,tables)
    ref=pd.read_csv(HERE.parent/"e358/metrics.csv")
    keys=["seed","stage","world","arm","horizon"]
    check=metrics.merge(ref,on=keys,validate="one_to_one")
    assert len(check)==80
    for k in (*scoring.MEASURES,"saving_pct"):
        np.testing.assert_allclose(check[k+"_x"],check[k+"_y"],atol=1e-8,rtol=0)
    seeds=metrics.groupby(["arm","seed","stage"])[["positive","half"]].all().reset_index()
    six=pd.read_csv(HERE.parent/"e330/six_conditions.csv")[["seed","world"]].merge(
        metrics.query("stage=='fit' and horizon=='total'"),on=["seed","world"],validate="one_to_many")
    for name,frame in (("metrics",metrics),("checks",pd.DataFrame(counts)),("by_seed",seeds),("six_conditions",six),
                       ("groups",groups),("activity",activity),("response",response)):
        frame.to_csv(HERE/(name+".csv"),index=False)
    print(metrics.groupby(["arm","horizon"])[["positive","half"]].sum())
    print(seeds.groupby(["arm","seed"]).half.all().groupby("arm").sum())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
