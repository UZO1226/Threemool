"""Bound the change of an equal-air NH4 contrast under blockwise air-effect errors."""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path("/home/jio/fcsrl_src/results")
OUT = Path(os.environ.get("E1172_OUT",ROOT/"e1172"))
TABLES = Path(os.environ.get("E1172_TABLES",HERE))
spec = importlib.util.spec_from_file_location("calendar_stats",HERE.parent/"e1121/report.py")
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)

PAIRS = (("U","N"),("H","F"),("N","F"))
LIMITS = (1.,1.5)
TERMS = ("gap","benchmark","clock_volume","day_clock_volume","clock_threshold",
         "day_clock_threshold","clock_worst","day_clock_worst")


def panel(trace):
    # Last coordinate is NH4. The first four are realised block volumes in 1,000 m3.
    air = trace[...,0]
    blocks = np.add.reduceat(air,[0,24,48,72],axis=-1)*.25/1000
    np.testing.assert_allclose(blocks.sum(-1),air.sum(-1)*.25/1000,rtol=1e-12)
    values = np.concatenate([blocks,trace[...,1].mean(-1)[...,None]],axis=-1)
    return values.reshape(len(values),27,5,5).mean(2)


def extract():
    result=[]
    for fit in range(113101,113109):
        with np.load(ROOT/f"e1131/dev_{fit}.npz") as nz,np.load(ROOT/f"e1132/fit_{fit}.npz") as uz:
            days=nz["day"]
            np.testing.assert_array_equal(days,uz["dev_raw_days"])
            trace=nz["trace"]
            neutral=trace[nz["arm"]=="B"]
            np.testing.assert_array_equal(neutral,uz["dev_raw_trace"][:1])
            uniform=uz["u"]
            arms=np.r_[nz["arm"],np.repeat("U",len(uniform))]
            settings=np.r_[nz["q"],[1,2,3,4,5,7,10]]
            values=np.concatenate([panel(trace),panel(uniform)])
            np.testing.assert_allclose(values[:len(trace),:,4],nz["metrics"][:,:,1].reshape(len(trace),27,5).mean(2))
            if result:
                np.testing.assert_array_equal(dates,days)
                np.testing.assert_array_equal(labels,arms)
                np.testing.assert_array_equal(grid,settings)
            dates,labels,grid=days,arms,settings
            result.append(values)
    OUT.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(OUT/"panels.npz",day=dates,arm=labels,setting=grid,values=result)


def match(daily,ids,w,budget):
    series=daily[np.r_[0,ids]]
    volume=series[:,:,:4].sum(-1)@w
    savings=100*(1-volume/volume[0])
    hits=np.flatnonzero(savings>=budget)
    if not len(hits):
        return np.full_like(series[0],np.nan)
    hi=hits[0]
    frac=(budget-savings[hi-1])/(savings[hi]-savings[hi-1])
    path=series[hi-1]+frac*(series[hi]-series[hi-1])
    np.testing.assert_allclose(w@path[:,:4].sum(1),volume[0]*(1-budget/100),rtol=1e-12)
    return path


def evaluate():
    with np.load(OUT/"panels.npz") as z:
        days=z["day"];arms=z["arm"];daily=z["values"].mean(0)
    weights=stats.weights(days)
    rows=[];verdict={}
    for budget in LIMITS:
        scores=np.full((len(weights),len(PAIRS),len(TERMS)),np.nan)
        exposure=np.full((len(weights),len(PAIRS),len(days),4),np.nan)
        for b,w in enumerate(weights):
            matches={a:match(daily,np.flatnonzero(arms==a),w,budget) for a in ("F","H","N","U")}
            u=matches["U"]-daily[0]
            k=abs(w@u[:,4])/(-w@u[:,:4].sum(1))
            for p,(a,c) in enumerate(PAIRS):
                diff=matches[a]-matches[c]
                x=w[:,None]*diff[:,:4]
                exposure[b,p]=x
                if not np.isfinite(x).all():
                    continue
                np.testing.assert_allclose(x.sum(),0,atol=1e-10)
                gap=w@diff[:,4]
                clock=abs(x.sum(0)).sum()
                separate=abs(x).sum()
                scores[b,p]=[gap,k,clock,separate,abs(gap)/clock if clock>1e-12 else np.inf,
                             abs(gap)/separate if separate>1e-12 else np.inf,gap-k*clock,gap-k*separate]
        for p,(a,c) in enumerate(PAIRS):
            for j,key in enumerate(TERMS):
                point,lo,hi,n=stats.summary(scores[:,p,j])
                rows.append([budget,a+"-"+c,key,point,lo,hi,n])
                if budget==1 and p==0 and key=="day_clock_worst":
                    verdict["primary"]=("incomplete" if n<399 else "positive_at_reference" if lo>0
                                        else "reversal_possible_at_reference" if hi<0 else "unresolved")
        np.savez_compressed(OUT/f"budget_{budget:g}.npz",score=scores,weighted_volume=exposure,weight=weights,
                            terms=TERMS,pairs=PAIRS)
    TABLES.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows,columns=["budget","pair","metric","point","lo","hi","draws"]).to_csv(TABLES/"summary.csv",index=False)
    (TABLES/"verdict.json").write_text(json.dumps(verdict,indent=2)+"\n")


if __name__=="__main__":
    extract()
    evaluate()
