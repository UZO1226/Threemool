"""Recompute the first morning's 22 scores from individual simulated paths before operating."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_pair import NEW, PROJECT, VALUE, WORLDS, HistoricalStudy, differences, morning, save_complete


def verify(root):
    seed, day = 10, "2021-05-06"
    study = HistoricalStudy(seed,root/PROJECT)
    plan = morning(root,study,"fit",day)
    parent = root/VALUE/"s10"
    rows = []
    with np.load(study.out/"models"/f"{day}.npz") as model:
        for method in NEW:
            scores = []
            for wi, world in enumerate(WORLDS):
                with np.load(parent/"scenarios"/"fit"/world/f"{day}.npz") as f:
                    x = differences(study.agent,f["terminal"])[0]
                    weights = model[method][wi]
                    per_member = f["during"] + np.sum(x[...,:weights.shape[-1]]*weights[None,:,None,:],axis=-1)
                    values = np.r_[0.,per_member.mean(axis=0).ravel()]
                    np.testing.assert_allclose(values,plan[method+"_cost"][wi,:,0],rtol=0,atol=1e-8)
                    scores.append(100*values/plan["volume"][wi])
            c = plan[method+"_cost"]
            allowed = (c[...,1:] <= [0.,0.,.05]).all(axis=(0,2))
            best = np.where(allowed,np.minimum(*scores),-np.inf).argmax()
            assert best == plan[method]
            rows.append(dict(seed=seed,day=day,method=method,code=best,water_feasible=int(allowed.sum()),
                             raw_predicted_saved_m3=c[0,best,0],refit_predicted_saved_m3=c[1,best,0]))
    save_complete(pd.DataFrame(rows),study.out/"first_plan_check.csv")
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    verify(p.parse_args().root)
