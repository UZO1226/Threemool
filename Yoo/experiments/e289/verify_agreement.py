"""Check agreement against average predictions on identical saved sensor readings."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def compare(model, trace, stage):
    days = trace["day"]
    take = np.isin(days,np.unique(days)[-20:]) if stage in ("early","late") else np.ones(len(days),bool)
    x = trace["decision_obs"][take].reshape(-1,len(model["mu"])).astype(float)
    design = np.column_stack([(x-model["mu"])/model["sd"],np.ones(len(x))])
    predicted = np.stack([(design@m).reshape(-1,3,4) for m in model["separate"]])
    ave = predicted.mean(axis=0)
    limit = np.array([0.,0.,.05])
    common = ((predicted[...,0] > 0) & (predicted[...,1:] <= limit).all(axis=-1)).all(axis=0)
    average = (ave[...,0] > 0) & (ave[...,1:] <= limit).all(axis=-1)
    assert not (common & ~average).any()
    def choose(gain, mask):
        return np.column_stack([np.zeros(len(x)),np.where(mask,gain,-np.inf)]).argmax(axis=1)
    a = choose(predicted[...,0].min(axis=0), common)
    b = choose(ave[...,0], average)
    np.testing.assert_array_equal(a,trace["profile"][take].ravel())
    assert not ((a != 0) & (b == 0)).any()
    return dict(slots=len(a),both_neutral=((a==0)&(b==0)).sum(),only_average=((a==0)&(b!=0)).sum(),
                same_active=((a==b)&(a!=0)).sum(),different_active=((a!=b)&(a!=0)).sum())


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seeds",nargs="+",type=int,choices=range(10,15),default=range(10,15))
    args=p.parse_args()
    rows=[]
    for seed in args.seeds:
        d=args.root/"e289_profile_response"/f"s{seed}"
        with np.load(d/"model.npz") as head:
            model=dict(head)
        for stage in ("fit","check","early","late"):
            for w in ("raw","refit"):
                with np.load(d/stage/w/"agreement.npz") as trace:
                    rows.append(dict(seed=seed,stage=stage,world=w,**compare(model,trace,stage)))
    print(pd.DataFrame(rows).to_csv(index=False),end="")
