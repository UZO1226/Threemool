"""Calendar-paired concordance inside exact neutral NH4 floor ties."""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from floor_pairs import HERE, OUT, FITS

spec = importlib.util.spec_from_file_location("calendar_stats", HERE.parent/"e1121/report.py")
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)
TABLES = Path(os.getenv("E1168_TABLES", HERE))
TOL = 1e-8


def compare(x, y, eligible, left, right):
    # One row per stage, date, member. Columns are the three scores.
    dx = x[:,left] - x[:,right]
    dy = y[:,left] - y[:,right]
    valid = eligible[:,left] & eligible[:,right] & (np.abs(dy) > TOL)
    credit = np.where(np.abs(dx) <= TOL, .5, dx*np.sign(dy)[...,None] > 0)
    return (valid[...,None]*credit).sum((0,2)), valid.sum((0,2))


def main():
    left, right = np.triu_indices(27, 1)
    wins = np.zeros((3,len(left),3))
    counts = np.zeros((3,len(left)),int)
    effects, indicators = [], []
    dates = None
    for fit in FITS:
        with np.load(OUT/f"fit_{fit}.npz") as z:
            if dates is not None: np.testing.assert_array_equal(dates,z["day"])
            dates = z["day"]
            x = z["score"].reshape(6,27,5,3)
            effect = z["effect"].reshape(6,27,5,4)
            eligible = z["state"][:,:,0].reshape(6,27,5)==0
        for k in range(3):
            num, den = compare(x,effect[...,k+1],eligible,left,right)
            wins[k] += num
            counts[k] += den
        effects.append(effect)
        indicators.append(eligible)
    w = stats.weights(dates)
    pair_weight = w[:,left]*w[:,right]
    rows = []
    verdict = {}
    for k,metric in enumerate(("nh","nh_minutes","do_minutes")):
        den = pair_weight @ counts[k]
        num = pair_weight @ wins[k]
        c = np.divide(num,den[:,None],out=np.full_like(num,np.nan),where=den[:,None]>0)
        f,h,slope = c.T
        for name, values in zip(("F","H","trend","F-random","F-trend","F-H"),(f,h,slope,f-.5,f-slope,f-h)):
            point, lo, hi, size = stats.summary(values)
            rows.append([metric,name,point,lo,hi,size,counts[k].sum(),(counts[k]>0).sum()])
            if metric=="nh" and name.startswith("F-"):
                verdict[name] = ("insufficient" if size!=399 else "superior" if lo>0
                                 else "inferior" if hi<0 else "unresolved")
    mask = np.stack(indicators)
    panel = np.stack(effects)
    context = []
    for j in range(6):
        m = mask[:,j]
        context.append([j+1,int(m.sum()),int(m.any((0,2)).sum()),
                        *(panel[:,j][m].mean(0) if m.any() else np.full(4,np.nan))])
    TABLES.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows,columns=["metric","contrast","estimate","lo","hi","draws","pairs","date_pairs"]).to_csv(TABLES/"concordance.csv",index=False)
    pd.DataFrame(context,columns=["stage","floor_cases","dates","air_change_m3","nh_change","nh_minutes","do_minutes"]).to_csv(TABLES/"support.csv",index=False)
    (TABLES/"verdict.json").write_text(json.dumps(verdict,indent=2)+"\n")


if __name__ == "__main__":
    main()
