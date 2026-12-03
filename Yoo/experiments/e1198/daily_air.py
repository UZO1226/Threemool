"""Match aeration separately on each development date for two frozen controllers."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e1182"))
import support
sys.path.insert(0, str(HERE.parent / "e139"))
from curves import overlap

ROOT = support.ROOT
OUT = Path(os.environ.get("E1198_OUT", ROOT/"e1198"))
TABLES = Path(os.environ.get("E1198_TABLES", HERE))
METRICS = ("nh4_min", "nh4_excess", "do_min")


def dates(prefix):
    split = json.loads((HERE.parent/"e30/data_manifest.json").read_text())["splits"]
    prohibited = set(split["val"] + split["test"])
    prohibited.update(d for i,d in enumerate(split["train"]) if i//7 in (3,7,11,15,19,23))
    all_days = np.array(split["train"][prefix:prefix+40])
    mask = np.array([d not in prohibited for d in all_days])
    assert mask.sum() == {108:29,148:33}[prefix]
    return all_days, mask


def inference(gaps, days, common):
    if not common.any():
        return np.full((400,3), np.nan)
    w = support.stats.weights(days)[:,common]
    totals = w.sum(1)
    w = np.divide(w,totals[:,None],out=np.full_like(w,np.nan),where=totals[:,None]>0)
    rng = np.random.default_rng(198)
    seeds = np.vstack([np.arange(5), rng.integers(5,size=(399,5))])
    return np.einsum("bd,bdm->bm", w, gaps[:,common][seeds].mean(1))


def main():
    archive, rows, results = {}, [], {}
    for prefix in (108,148):
        all_days, keep = dates(prefix)
        days = all_days[keep]
        with np.load(ROOT/f"e1181/prefix{prefix}.npz") as z:
            panel = z["daily"][:,[0,2]][:,:,:,keep]
        assert panel.shape == (5,2,5,len(days),5)
        bounds = np.empty((5,len(days),2))
        gaps = np.empty((5,len(days),3))
        for s in range(5):
            for d in range(len(days)):
                lo,hi,delta = overlap(panel[s,1,:,d],panel[s,0,:,d])
                bounds[s,d] = [lo,hi]
                gaps[s,d] = delta[:3]
        common = (bounds[...,1] > bounds[...,0]).all(0)
        draws = inference(gaps, days, common)
        valid = np.isfinite(draws[1:]).all(1)
        pooled = np.full((5,3),np.nan)
        if common.any():
            for s in range(5):
                base, risk = panel[s][:,:,common].mean(2)
                pooled[s] = overlap(risk,base)[2][:3]
        ci = np.quantile(draws[1:][valid],[.025,.975],axis=0) if valid.any() else np.full((2,3),np.nan)
        support_ok = common.mean()>=.8 and valid.all()
        result = dict(allowed=len(days),common=int(common.sum()),
                      per_seed=(bounds[...,1]>bounds[...,0]).sum(1).tolist(),
                      valid_draws=int(valid.sum()), support_ok=bool(support_ok),
                      passed=bool((ci[1,[0,2]]<0).all()) if support_ok else None)
        results[str(prefix)] = result
        for k,metric in enumerate(METRICS):
            rows.append([prefix,metric,draws[0,k],ci[0,k],ci[1,k],pooled.mean(0)[k]])
        for key,value in dict(days=days,common=common,bounds=bounds,gaps=gaps,draws=draws).items():
            archive[f"p{prefix}_{key}"]=value
    OUT.mkdir(parents=True,exist_ok=True)
    TABLES.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(OUT/"daily_air.npz",**archive)
    table = pd.DataFrame(rows,columns=["prefix","metric","daily","lo","hi","on_same_days_period_match"])
    table.to_csv(TABLES/"summary.csv",index=False)
    (TABLES/"verdict.json").write_text(json.dumps(results,indent=2)+"\n")
    print(table.round(4).to_string(index=False))
    print(results)


if __name__=="__main__":
    main()
