"""Compare minimum expected air subject to the same two daily exceedance ceilings."""
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e1198"))
from daily_air import dates, inference, ROOT

spec = spec_from_file_location("water_lp", HERE.parent/"e201/report.py")
lp = module_from_spec(spec)
spec.loader.exec_module(lp)
OUT = Path(os.environ.get("E1199_OUT", ROOT/"e1199"))
TABLES = Path(os.environ.get("E1199_TABLES", HERE))


def main():
    arrays, results, rows = {}, {}, []
    for prefix in (108,148):
        calendar, keep = dates(prefix)
        days = calendar[keep]
        with np.load(ROOT/f"e1181/prefix{prefix}.npz") as z:
            x = z["daily"][:,[0,2]][:,:,:,keep].transpose(0,3,1,2,4)[...,[0,1,3]]
        assert x.shape == (5,len(days),2,5,3)
        origin = x[:,:,0,2]
        weights = np.full(x.shape[:-1],np.nan)
        for s in range(5):
            for d in range(len(days)):
                for a,points in enumerate(x[s,d]):
                    w = lp.minimum_air(points,origin[s,d,1:])
                    if w is not None:
                        weights[s,d,a] = w
        outcome = np.einsum("sdak,sdakm->sdam",weights,x)
        feasible = np.isfinite(outcome[...,0])
        assert feasible[:,:,0].all()
        assert np.all(outcome[:,:,0,0]<=origin[:,:,0]+1e-6)
        common = feasible[:,:,1].all(0)
        volumes = np.stack([origin[:,:,0],outcome[:,:,0,0],outcome[:,:,1,0]],axis=-1)
        mean = inference(volumes,days,common)
        saving = 100*(1-mean[:,2]/mean[:,1])
        finite = np.isfinite(saving[1:])
        lo,hi = np.percentile(saving[1:][finite],[2.5,97.5]) if finite.any() else (np.nan,np.nan)
        enough = common.mean()>=.80 and finite.all()
        outcome_mean = outcome[:,common].mean((0,1)) if common.any() else np.full((2,3),np.nan)
        caps_mean = origin[:,common,1:].mean((0,1)) if common.any() else [np.nan,np.nan]
        rows.append([prefix,*mean[0],saving[0],lo,hi,*caps_mean,*outcome_mean[0,1:],*outcome_mean[1,1:]])
        results[str(prefix)] = dict(days=len(days),common=int(common.sum()),valid_draws=int(finite.sum()),
                    feasible_by_seed=feasible[:,:,1].sum(1).tolist(),support_ok=bool(enough),
                    passed=bool(saving[0]>=1 and lo>0) if enough else None)
        for name,arr in dict(days=days,weights=weights,origin=origin,outcome=outcome,
                             common=common,saving=saving).items():
            arrays[f"p{prefix}_{name}"] = arr
    OUT.mkdir(parents=True,exist_ok=True)
    TABLES.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(OUT/"solutions.npz",**arrays)
    table = pd.DataFrame(rows,columns=["prefix","native_air","base_air","risk_air","saved_pct","lo","hi",
                                 "cap_nh","cap_do","base_nh","base_do","risk_nh","risk_do"])
    table.to_csv(TABLES/"summary.csv",index=False)
    (TABLES/"verdict.json").write_text(json.dumps(results,indent=2)+"\n")
    print(table.round(4).to_string(index=False))
    print(results)


if __name__=="__main__":
    main()
