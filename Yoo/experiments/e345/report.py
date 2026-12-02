"""Quantify signed dose tracking separately from air and water on the closed-loop paths."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from check_tracking import run as tracking_report

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e330"))
from verify_bound import physical

ARMS = ("metered","even","odd","half_request")
MEASURES = ("air","nh","do","mean_nh4")


def analyze(root, seed, stage, world):
    cell = Path(f"s{seed}")/stage/world
    with np.load(root/"e325_overnight"/cell/"neutral.npz") as ref:
        neutral = np.stack([ref[k] for k in ("air","nh4","max_do")], axis=-1)
        day,member = ref["day"],ref["member"]
    outcomes, operating = [], []
    for arm in ARMS:
        with np.load(root/"e345_metered_pulse"/cell/(arm+".npz")) as f:
            trace,ledger,codes = [f[k] for k in ("trace","ledger","code")]
            np.testing.assert_array_equal(day,f["day"])
            np.testing.assert_array_equal(member,f["member"])
        key = dict(seed=seed, stage=stage, world=world, arm=arm)
        for name,end in (("day",95),("total",120)):
            before,after = physical(neutral,end), physical(trace,end)
            diff=(after-before).mean(axis=0)
            safe=(diff[1:] <= [0.,0.,.05]).all()
            saving=-100*diff[0]/before[:,0].mean()
            outcomes.append(dict(**key,horizon=name,**dict(zip(MEASURES,diff)),
                                 saving_pct=saving,safe=safe,positive=safe and saving>0,half=safe and saving>=.5))
        valid = codes>0
        base,full,actual,residual = ledger[valid].transpose(2,0,1)
        target = .125*(full-base)
        local = .25*(actual-base)
        block_error=(local-target).reshape(-1,2,6).sum(axis=2)
        np.testing.assert_allclose(block_error, residual[:,[5,11]],atol=1e-8,rtol=0)
        starts = 6*((codes[valid]-1)//3)
        early_change = np.array([.25*(actual_path[start:start+12,0]-neutral_path[start:start+12,0]).sum()
                                 for start,actual_path,neutral_path in zip(starts,trace[valid],neutral[valid])])
        pulse_diff = early_change.sum()/len(codes)
        operating.append(dict(**key,active=int(valid.sum()),local_target=target.sum()/len(codes),
                              local_delivered=local.sum()/len(codes),pulse_delta=pulse_diff,
                              remainder_delta=outcomes[-1]["air"]-pulse_diff,
                              block_abs_error_sum=np.abs(block_error).sum(),blocks=block_error.size,
                              distinct=int(np.count_nonzero(full!=base)),
                              changed=int(np.count_nonzero(actual!=base))))
    return outcomes,operating


def report(root):
    rows,ops=[],[]
    for seed in range(10,15):
        for stage in ("fit","check"):
            for world in ("raw","refit"):
                a,b=analyze(root,seed,stage,world)
                rows.extend(a)
                ops.extend(b)
    frame=pd.DataFrame(rows)
    old=pd.read_csv(HERE.parent/"e344/metrics.csv")
    all_arms=pd.concat([frame,old], ignore_index=True)
    all_arms.to_csv(HERE/"metrics.csv",index=False)
    physical_ops=pd.DataFrame(ops)
    physical_ops.to_csv(HERE/"dose.csv",index=False)
    seeds=all_arms.groupby(["arm","seed","stage"])[["positive","half"]].all()
    seeds.to_csv(HERE/"by_seed.csv")
    targets=pd.read_csv(HERE.parent/"e330/six_conditions.csv")[["seed","world"]]
    targets.merge(all_arms.query("stage=='fit' and horizon=='total'"),on=["seed","world"],
                  validate="one_to_many").to_csv(HERE/"six_conditions.csv",index=False)
    print(frame.groupby(["arm","horizon"])[["positive","half"]].sum())
    print(seeds.groupby(["arm","seed"]).all().groupby("arm").sum())
    summary=physical_ops.groupby("arm").sum(numeric_only=True)
    print((summary.block_abs_error_sum/summary.blocks).rename("mean_abs_block_error_m3"))
    tracking_report(root)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    report(p.parse_args().root)
