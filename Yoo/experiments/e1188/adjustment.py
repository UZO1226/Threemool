"""Fixed upstream inflow adjustment for the archived paired-date label assignments."""
from itertools import product
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e1187"))
import precision

ROOT=precision.support.ROOT
OUT=Path(os.getenv("E1188_OUT",ROOT/"e1188"))
TABLES=Path(os.getenv("E1188_TABLES",HERE))


def outcomes(raw):
    nh=raw[:,1:,0]
    do=raw[:,1:,2:5].max(-1)
    return np.column_stack([raw[:,:95,7].sum(1)*.25,nh.mean(1),
                            (nh>4).sum(1)*15,(do>2).sum(1)*15])


def distributions(y,x,pairs,slope):
    flip=np.array(list(product((0,1),repeat=len(pairs))))
    index=np.arange(len(pairs))
    a=pairs[index,flip]
    b=pairs[index,1-flip]
    ya,yb=y[a].mean(1),y[b].mean(1)
    out=ya-yb-(x[a].mean(1)-x[b].mean(1))[:,None]*slope
    out[:,0]*=-100/yb[:,0]
    return out


def main():
    days,raw=precision.support.read()
    x=raw[:,0,5]
    y=outcomes(raw)
    fit=precision.neighbors(days[:63])
    assert days[62]<days[63] and fit.max()<63
    dx=x[fit[:,1]]-x[fit[:,0]]
    dy=y[fit[:,1]]-y[fit[:,0]]
    assert dx@dx>0
    slope=(dx@dy)/(dx@dx)
    out=dict(days=days,x=x,y=y,fit_pairs=fit,slope=slope)
    table=[]
    with np.load(ROOT/"e1187/placebo.npz") as z:
        np.testing.assert_array_equal(z["days"],days[63:])
        np.testing.assert_allclose(z["metrics"],y[63:])
        for period in ("early","late"):
            pairs=z[period+"_pairs"]+63
            base=distributions(y,x,pairs,np.zeros(4))
            final=distributions(y,x,pairs,slope)
            np.testing.assert_allclose(base,z[period+"_diff"],rtol=0,atol=1e-10)
            out[period+"_pairs"]=pairs
            out[period+"_adjusted"]=final
            q0,q1=np.quantile([base,final],.95,axis=1,method="inverted_cdf")
            for i,(metric,margin) in enumerate(zip(precision.METRICS,precision.MARGINS)):
                table.append((period,metric,q0[i],q1[i],q1[i]-q0[i],margin))
    result=pd.DataFrame(table,columns=["period","metric","unadjusted_q95","adjusted_q95","change","margin"])
    primary=result[result.metric=="do_minutes"]
    verdict=dict(repeated_reduction=bool((primary.change<0).all()),
                 both_within=bool((primary.adjusted_q95<=primary.margin).all()),training_pairs=len(fit))
    OUT.mkdir(parents=True,exist_ok=True)
    TABLES.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(OUT/"adjustment.npz",**out)
    result.to_csv(TABLES/"summary.csv",index=False)
    (TABLES/"verdict.json").write_text(json.dumps(verdict,indent=2)+"\n")
    print(result.to_string(index=False))
    print("slopes",slope,verdict)


if __name__=="__main__":
    main()
