"""Retain the original shielded FCSRL neutral baseline when comparing the alternative feedback source."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from crossed import PROJECT, STAGES, WORLDS, METRICS, water_and_air, save_complete


def compare(root):
    rows=[]
    for stage in STAGES:
        for world in WORLDS:
            out=root/PROJECT/"feedback"/stage/world/"park"
            for seed in range(10,15):
                source=root/"e329_repeat_transfer"/f"s{seed}"/stage/world/"neutral.npz"
                with np.load(source) as f:
                    days,members=f["day"],f["member"]
                    neutral=np.concatenate((f["short"],f["tail"]),axis=1)
                for method in ("neutral","rule002"):
                    with np.load(out/(method+".npz")) as f:
                        np.testing.assert_array_equal(f["day"],days)
                        np.testing.assert_array_equal(f["member"],members)
                        trace=f["values"]
                    for name,end in (("day",95),("total",120)):
                        baseline=water_and_air(neutral[:,:end]).mean(0)
                        delta=water_and_air(trace[:,:end]).mean(0)-baseline
                        pct=-100*delta[0]/baseline[0]
                        rows.append(dict(reference_seed=seed,stage=stage,world=world,method=method,horizon=name,
                                         **dict(zip(METRICS,[*delta,pct])),passed=bool((delta[1:]<=[0,0,.05]).all() and pct>0)))
    f=pd.DataFrame(rows)
    save_complete(f,root/PROJECT/"original_baseline.csv")
    print(f.groupby(["method","horizon"]).passed.sum().to_string())


if __name__=="__main__":
    compare(Path(sys.argv[1]))
