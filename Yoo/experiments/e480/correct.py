"""Propagate time-aligned daily choices through the physical dose and opportunity studies."""
import argparse
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e475"))
import dose
spec=importlib.util.spec_from_file_location("dose_audit",HERE.parent/"e475"/"audit.py")
audit=importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
spec=importlib.util.spec_from_file_location("dose_opportunity",HERE.parent/"e476"/"opportunity.py")
opportunity=importlib.util.module_from_spec(spec)
spec.loader.exec_module(opportunity)

PROJECT="e480_asof_magnitudes"
PARENT="e478_asof_influent"
BOUNDS="e480_asof_opportunities"


def run(root, seed, smoke):
    folder=f"s{seed}"
    dest=root/PROJECT/folder
    dest.mkdir(exist_ok=True,parents=True)
    study=None
    log=[]
    stages=("check",) if smoke else ("fit","check")
    for stage in stages:
        for world in dose.pi.WORLDS:
            prefix=f"{stage}_{world}"
            with np.load(root/PARENT/folder/f"{prefix}_change.npz") as new, np.load(
                    root/"e473_daily_inflow_policy"/folder/f"{prefix}_change.npz") as old:
                day,member=new["day"],new["member"]
                np.testing.assert_array_equal(day,old["day"])
                np.testing.assert_array_equal(member,old["member"])
                mask,original=new["mask"],new["trace"]
                old_mask=old["mask"]
                same=mask==old_mask
                np.testing.assert_array_equal(original[same],old["trace"][same])
            for method,gains in dose.DOSE.items():
                path=dest/f"{prefix}_{method}.npz"
                with np.load(root/dose.PROJECT/folder/path.name) as prior:
                    for k,v in (("day",day),("member",member),("mask",old_mask)):
                        np.testing.assert_array_equal(prior[k],v)
                    code=prior["code"]
                    before=prior["trace"]
                    if path.exists():
                        with np.load(path) as existing:
                            for k,v in (("day",day),("member",member),("mask",mask),("code",code)):
                                np.testing.assert_array_equal(existing[k],v)
                            trace,physical=existing["trace"],existing["audit"]
                    elif same.all():
                        trace,physical=before,prior["audit"]
                    else:
                        if study is None:
                            study=dose.pi.HistoricalStudy(seed,root/PROJECT)
                        trace,physical=dose.simulate(study,stage,world,code,mask,gains)
                    audit.inspect(trace,physical,original,code,mask,gains)
                    np.testing.assert_array_equal(trace[same],before[same])
                    np.testing.assert_array_equal(physical[same],prior["audit"][same])
                    log.append(dict(seed=seed,stage=stage,world=world,method=method,replayed=not same.all(),
                                    changed_commands=(~same).sum(),changed_paths=(trace!=before).any(axis=(1,2)).sum()))
                    if not smoke and not path.exists():
                        dose.pi.publish(path,day=day,member=member,code=code,mask=mask,trace=trace,audit=physical)
            print(seed,stage,world,"paired dose profiles checked",flush=True)
            if smoke:
                assert not same.all()
                return
    pd.DataFrame(log).to_csv(dest/"comparison.csv",index=False)
    opportunity.run(root,seed,False,dose_project=PROJECT,project=BOUNDS)


def report(root):
    audit.report(root,output=HERE,parent_report=HERE.parent/"e478",parent_project=PARENT,project=PROJECT)
    for project,file,out in ((PROJECT,"comparison","comparison"),(BOUNDS,"bounds","bounds"),
                             (BOUNDS,"metrics","opportunity_metrics"),(BOUNDS,"witness","witness")):
        pd.concat([pd.read_csv(root/project/f"s{s}"/f"{file}.csv") for s in range(10,15)]).to_csv(
            HERE/f"{out}.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if a.seed is None:
        report(a.root)
    else:
        run(a.root,a.seed,a.smoke)
