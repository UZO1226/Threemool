"""Replay the first allowed request from the six decisions and mix complete days explicitly."""
import json
from importlib.util import module_from_spec, spec_from_file_location
import sys

import numpy as np
import pandas as pd
from first_cut import HERE, METRICS, MODES, OUT, ROOT, TABLES
sys.path.insert(0, str(HERE.parent/"e1161"))
spec = spec_from_file_location("checks",HERE.parent/"e1161/verify.py")
checks = module_from_spec(spec)
spec.loader.exec_module(checks)


def main():
    manifest = json.loads((HERE.parent/"e30/data_manifest.json").read_text())["splits"]
    excluded = set(manifest["val"]+manifest["test"])
    excluded.update(d for i,d in enumerate(manifest["train"]) if i//7 in (3,7,11,15,19,23))
    tab = pd.read_csv(TABLES/"summary.csv").set_index(["period","mode","metric"]).sort_index()
    result = json.loads((TABLES/"verdict.json").read_text())
    p = json.loads((HERE.parent/"e1161/locked.json").read_text())["H"]["partial"]
    with np.load(OUT/"first_cut.npz") as archive:
        for group,period,stage in [(3,"early","held"),(4,"late","dev_raw")]:
            days = archive[period+"_days"]
            all_fits = []
            for i,fit in enumerate(range(113101,113109)):
                with (np.load(ROOT/f"e1139/{stage}_{fit}.npz") as z,
                      np.load(ROOT/f"e1156/run_{group}_{fit}.npz") as lib):
                    mask = np.array([d not in excluded for d in z["day"]])
                    np.testing.assert_array_equal(z["day"][mask], days)
                    np.testing.assert_array_equal(z["day"],lib["day"])
                    idx = np.flatnonzero(mask.repeat(5))
                    fi = np.flatnonzero((z["arm"]=="F") & (z["setting"]==20)).item()
                    acts = z["actions"][fi][idx]
                    # Stop scanning when the live policy would first accept.
                    first = np.array([next((2**k for k,b in enumerate(row) if b),0) for row in acts])
                    path = lib["library"][first,idx]
                    trace = z["trace"][[0,fi]][:,idx]
                    air,nh,do = np.moveaxis(trace,-1,0)
                    raw = np.stack([air.sum(-1)*.25,nh.mean(-1),(nh>4).sum(-1)*15,(do>2).sum(-1)*15],-1)
                    panel = np.concatenate([raw,path[None]]).reshape(3,len(days),5,4).mean(2)
                    np.testing.assert_allclose(panel,archive[period+"_runs"][i])
                    all_fits.append(panel)
            data = np.mean(all_fits,axis=0)
            curves,probs = [],[]
            for w in checks.bootstrap_days(days.astype("datetime64[D]")):
                neutral,full,first = np.average(data,weights=w,axis=1)
                active = np.array([full,first])
                observed = (1-p)*neutral+p*active
                savings = neutral[0]-observed[:,0]
                matched = np.full(4,np.nan)
                probs.append([np.nan,np.nan])
                if (savings>0).all():
                    prob = savings.min()/(neutral[0]-active[:,0])
                    probs[-1] = prob/p
                    outcomes = prob[:,None]*active + (1-prob[:,None])*neutral
                    matched = outcomes[1]-outcomes[0]
                delta = np.vstack([observed-neutral,matched])
                delta[:,0] *= -100/neutral[0]
                curves.append(delta)
            np.testing.assert_allclose(np.array(probs).T,archive[period+"_mix"],atol=1e-10)
            curves = np.array(curves)
            for j, mode in enumerate(MODES):
                finite = curves[1:,j]
                finite = finite[np.isfinite(finite).all(1)]
                lo,hi = np.percentile(finite,[2.5,97.5],axis=0) if len(finite) else np.full((2,4),np.nan)
                block = tab.loc[(period,mode)].loc[list(METRICS)]
                np.testing.assert_allclose(block[["point","lo","hi"]],np.stack([curves[0,j],lo,hi],1),atol=1e-9)
                assert (block.valid_draws==len(finite)).all()
            ok = bool(hi[1]<0 and (curves[0,2,2:]<=1e-10).all()) if len(finite)==399 and np.isfinite(curves[0,2]).all() else None
            assert result["periods"][period]["passed"]==ok
    print("Verified raw sequential requests and 1,640 paths, daily matching, 24 result rows and period decisions.")


if __name__=="__main__":
    main()
