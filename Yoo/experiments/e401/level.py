"""Split the observed response table by the measured NH4 at the end of the trial step."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e399"))
import controller

PROJECT = "e401_response_level"


def run(root,seed):
    with np.load(root/"e324_interleaved_starts"/f"s{seed}"/"rules_check.npz") as archive:
        days = archive["training_days"][:-1]
    nh4 = []
    for world in controller.pi.WORLDS:
        for day in days:
            name = Path(f"s{seed}")/world/(day+".npz")
            with np.load(root/"e380_action_values"/name) as start, np.load(root/"e393_probe_costs"/name) as end:
                for k in ("day","code","member"):
                    np.testing.assert_array_equal(start[k],end[k])
                active = end["code"]>0
                values = start["x"][active,0]+end["response"][active,1]
                np.testing.assert_array_equal(values,values.astype(np.float32).astype(float))
                nh4.extend(values)
    cutpoint = float(np.median(nh4))
    controller.run(root,seed,cutpoint=cutpoint,project=PROJECT)
    dest = root/PROJECT/f"s{seed}"/"threshold.csv"
    pd.DataFrame([dict(seed=seed,nh4=cutpoint,active_observations=len(nh4))]).to_csv(dest,index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,choices=range(10,15))
    args=p.parse_args()
    if args.seed is None:
        controller.summarize(args.root,project=PROJECT,out=HERE)
        pd.concat([pd.read_csv(args.root/PROJECT/f"s{s}"/"threshold.csv") for s in range(10,15)]).to_csv(
            HERE/"thresholds.csv",index=False)
    else:
        run(args.root,args.seed)
