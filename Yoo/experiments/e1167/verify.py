"""Reconstruct budget mixtures from schedule IDs and check both paired decisions."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=Path("/home/jio/fcsrl_src/results")
OUT=Path(os.getenv("E1167_OUT",ROOT/"e1167"))
TABLES=Path(os.getenv("E1167_TABLES",HERE))


def main():
    cells=[]
    with np.load(OUT/"cal_clock.npz") as cal, np.load(ROOT/"e1138/calibration.npz") as prior:
        np.testing.assert_array_equal(prior["pools"][2],cal["nh4"])
        np.testing.assert_array_equal(np.sort(cal["state"][:,:,0].T),cal["nh4"])
        np.testing.assert_array_equal(np.percentile(cal["scores"],[2.5,5,7.5,10,12.5,15,20,25,35],axis=-1),cal["threshold"])
        train=cal["day"]
    for fit in range(113101,113109):
        with (np.load(OUT/f"fit_{fit}.npz") as new, np.load(ROOT/f"e1166/fit_{fit}.npz") as old,
              np.load(ROOT/f"e1164/fit_{fit}.npz") as source):
            days=new["day"]
            assert max(train)<min(days)
            np.testing.assert_array_equal(days,source["day"])
            lib=source["library"][1]
            rows=[lib[0]]
            for code in (old["code"][1],new["code"]):
                rows.extend(lib[code.reshape(27,135),np.arange(135)])
            mat=np.stack(rows)
            np.testing.assert_array_equal(mat[28:].reshape(3,9,135,4),new["metrics"])
            cells.append(mat.reshape(55,27,5,4).mean(2))
    daily=np.mean(cells,axis=0)
    dates=days.astype("datetime64[D]")
    offsets=(dates-dates[0]).astype(int)
    span=offsets[-1]+1
    rng=np.random.default_rng(1121)
    weights=[np.ones(len(days))]
    for _ in range(399):
        sample=[(i+j)%span for i in rng.integers(span,size=(span+3)//4) for j in range(4)]
        weights.append(np.bincount(sample[:span],minlength=span)[offsets])
    average=np.array([np.average(daily,axis=1,weights=w) for w in weights])
    changes=average[:,1:]-average[:,:1]
    changes[...,0]*=-100/average[:,:1,0]
    curves=changes.reshape(400,2,3,9,4)
    matched=pd.read_csv(TABLES/"matched.csv").set_index(["budget","contrast","metric"])
    support=pd.read_csv(TABLES/"support.csv").set_index(["budget","calibration","arm"])
    assert len(matched)==108 and len(support)==12
    verdict={}
    for target in (.9,1.):
        all_points={}
        for w,mode in enumerate(("old","new")):
            for a,arm in enumerate(("F","H","N")):
                samples=np.full((400,3),np.nan)
                neutral=0
                for j,curve in enumerate(curves[:,w,a]):
                    lo=np.zeros(4)
                    for q,hi in enumerate(curve):
                        if lo[0]<target<=hi[0]:
                            p=(hi[0]-target)/(hi[0]-lo[0])
                            path=p*lo+(1-p)*hi
                            np.testing.assert_allclose(path[0],target)
                            samples[j]=path[1:]
                            neutral+=int(q==0 and j>0)
                            break
                        lo=hi
                row=support.loc[target,mode,arm]
                assert tuple(row)==(np.isfinite(samples[0,0]),np.isfinite(samples[1:,0]).sum(),neutral)
                all_points[f"{mode}_{arm}"]=samples
            for pair in ("F-N","H-N","F-H"):
                a,b=pair.split("-")
                all_points[f"{mode}_{pair}"]=all_points[f"{mode}_{a}"]-all_points[f"{mode}_{b}"]
        for name in ("F","H","N","F-N","H-N","F-H"):
            all_points["change_"+name]=all_points["new_"+name]-all_points["old_"+name]
        for name,v in all_points.items():
            for k,metric in enumerate(("mean_nh4","nh4_minutes","do_minutes")):
                finite=v[1:,k][np.isfinite(v[1:,k])]
                bounds=np.percentile(finite,[2.5,97.5]) if finite.size else [np.nan]*2
                np.testing.assert_allclose(matched.loc[target,name,metric],[v[0,k],*bounds,len(finite)],atol=1e-9,equal_nan=True)
                if target==.9 and k==0 and name in ("change_F-N","new_F-N"):
                    key="change_in_F_minus_N" if name.startswith("change") else "recalibrated_F_minus_N"
                    verdict[key]="insufficient_support" if len(finite)!=399 or not np.isfinite(v[0,k]) else (
                        "lower" if bounds[1]<0 else "higher" if bounds[0]>0 else "unresolved")
    assert json.loads((TABLES/"verdict.json").read_text())==verdict
    print("Verified both calibration references in run, independent schedule lookups, 108 contrast rows, 12 support rows and verdict.")


if __name__=="__main__":
    main()
