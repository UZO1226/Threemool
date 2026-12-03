"""Enumerate paired placebo date labels for logged plant operation."""
from itertools import product
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e1182"))
import support

OUT=Path(os.getenv("E1187_OUT",support.ROOT/"e1187"))
TABLES=Path(os.getenv("E1187_TABLES",HERE))
MARGINS=np.array([1.,.05,1860/432,720/432])
METRICS=("air_pct","mean_nh4","nh4_minutes","do_minutes")


def neighbors(days):
    dates=days.astype("datetime64[D]")
    i=0
    pairs=[]
    while i+1<len(days):
        if dates[i+1]-dates[i]==np.timedelta64(1,"D"):
            pairs.append((i,i+1))
            i+=2
        else:
            i+=1
    return np.asarray(pairs,dtype=int)


def main():
    dates,raw=support.read()
    days=dates[63:]
    observed=raw[63:]
    nh=observed[:,1:,0]
    do=observed[:,1:,2:5].max(axis=-1)
    metrics=np.column_stack([observed[:,:95,7].sum(1)*.25,nh.mean(1),
                             (nh>4).sum(1)*15,(do>2).sum(1)*15])
    assert np.isfinite(metrics).all() and (metrics[:,0]>0).all()
    data=dict(days=days,metrics=metrics,margins=MARGINS)
    rows=[]
    details=[]
    for period,idx in (("early",np.arange(21)),("late",np.arange(21,41))):
        pairs=idx[neighbors(days[idx])]
        n=len(pairs)
        assert n>0 and len(np.unique(pairs))==2*n
        flip=np.array(list(product([0,1],repeat=n)))
        a=metrics[pairs[np.arange(n),flip]].mean(1)
        b=metrics[pairs[np.arange(n),1-flip]].mean(1)
        diff=a-b
        diff[:,0]=(b[:,0]-a[:,0])/b[:,0]*100
        assert len(diff)==2**n
        data[f"{period}_pairs"]=pairs
        data[f"{period}_diff"]=diff
        high=np.quantile(diff,.95,axis=0,method="inverted_cdf")
        for name,q,margin in zip(METRICS,high,MARGINS):
            rows.append((period,name,q,margin,q<=margin))
        max_ratio=np.max(diff/MARGINS,axis=1)
        nominal=(diff[:,0]>=1)&np.all(diff[:,1:]<=MARGINS[1:],axis=1)
        details.append((period,len(idx),n,len(diff),np.quantile(max_ratio,.95,method="inverted_cdf"),
                        int(nominal.sum()),nominal.mean()))
    OUT.mkdir(parents=True,exist_ok=True)
    TABLES.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(OUT/"placebo.npz",**data)
    tab=pd.DataFrame(rows,columns=("period","metric","q95","target_scale","within"))
    info=pd.DataFrame(details,columns=("period","eligible_days","pairs","assignments","q95_max_ratio",
                                       "nominal_count","nominal_fraction"))
    tab.to_csv(TABLES/"summary.csv",index=False)
    info.to_csv(TABLES/"assignments.csv",index=False)
    print(tab.to_string(index=False))
    print(info.to_string(index=False))


if __name__=="__main__":
    main()
