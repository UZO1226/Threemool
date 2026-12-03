"""Rebuild physical metrics, absolute endpoints and paired intervals from saved steps."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TABLES = Path(os.getenv("E1163_TABLES", HERE))
ROOT = Path("/home/jio/fcsrl_src/results")
OUT = Path(os.getenv("E1163_OUT", ROOT/"e1163"))


def main():
    raw = []
    flags = []
    for fit in range(113101, 113109):
        with np.load(OUT/f"fit_{fit}.npz") as z, np.load(ROOT/f"e1137/fit_{fit}.npz") as ref:
            days = z["day"]
            np.testing.assert_array_equal(days, ref["day"])
            np.testing.assert_array_equal(z["world"], ["recorded","clock"])
            np.testing.assert_array_equal(z["schedule"], ["B","F_recorded","F_clock","H_recorded","H_clock"])
            ids = list(zip(ref["arm"], ref["setting"]))
            native = [ids.index(x) for x in [("B",0),("F",20),("H",20)]]
            trace = z["trace"]
            archive = ref["trace"]
            for w, old in enumerate([0,2]):
                np.testing.assert_array_equal(trace[w, [0,1+w,3+w]], archive[old,native])
            flags.append(ref["actions"][[0,2],native[1],:,1:])
            air, nh4, do = trace.reshape(2,5,27,5,95,3).transpose(5,0,1,2,3,4)
            raw.append(np.stack([air.sum(-1)/4,nh4.mean(-1),(nh4>4).sum(-1)*15,
                                 (do>2).sum(-1)*15], axis=-1).mean(axis=3))
    data = np.mean(raw, axis=0)
    offsets=(days.astype('datetime64[D]')-np.datetime64(days[0])).astype(int)
    span=offsets[-1]+1
    rng=np.random.default_rng(1121)
    counts=[np.ones(len(days))]
    for _ in range(399):
        block=[(s+j)%span for s in rng.integers(span,size=(span+3)//4) for j in range(4)]
        counts.append(np.bincount(block[:span],minlength=span)[offsets])
    rows=pd.read_csv(TABLES/"cells.csv")
    effects=pd.read_csv(TABLES/"effects.csv")
    lock=json.loads((HERE.parent/"e1161/locked.json").read_text())
    samples=np.array([np.average(data,axis=2,weights=w) for w in counts])
    neutral=samples[:,:,:1]
    diff=samples-neutral
    diff[...,0] *= -100/neutral[...,0]
    estimates={}
    def check(row, v):
        assert row.draws==399
        np.testing.assert_allclose([row.point,row.lo,row.hi],[v[0],*np.percentile(v[1:],[2.5,97.5])],atol=1e-10)
    for row in rows.itertuples():
        w=["recorded","clock"].index(row.world)
        s=["recorded","clock"].index(row.schedule)
        k=["air_saving_pct","mean_nh4","nh4_minutes","do_minutes"].index(row.metric)
        f,h=diff[:,w,1+s,k],diff[:,w,3+s,k]
        v={"F":f,"H":h,"F_minus_H_common":min(lock[a]["partial"] for a in ["F","H"])*(f-h)}[row.rule]
        check(row,v)
        estimates[row.rule,row.metric,w,s]=v
    assert len(rows)==len(estimates)==48 and len(effects)==60
    for row in effects.itertuples():
        a,b,c,d=[estimates[row.rule,row.metric,w,s] for w,s in [(0,0),(0,1),(1,0),(1,1)]]
        values={"allocation":(c-a+d-b)/2,"timing":(b-a+d-c)/2,"total":d-a,
                "allocation_minus_timing":c-b,"interaction":d-c-b+a}
        check(row,values[row.effect])
    subset=effects.query("rule=='F' and metric=='mean_nh4'").set_index("effect")
    expected="unresolved"
    if subset.loc["timing","lo"]>0 and subset.loc["allocation_minus_timing","hi"]<0:
        expected="timing"
    if subset.loc["allocation","lo"]>0 and subset.loc["allocation_minus_timing","lo"]>0:
        expected="allocation"
    assert json.loads((TABLES/"verdict.json").read_text())["F_mean_nh4"]==expected
    f=np.array(flags)
    print("Verified 8 native trajectory sets, 48 cells, 60 effects and decision:",expected)
    print("F cuts per day R/C:",f.sum(-1).mean(axis=(0,2)),"fraction any switch:",(f[:,0]!=f[:,1]).any(-1).mean())


if __name__=="__main__":
    main()
