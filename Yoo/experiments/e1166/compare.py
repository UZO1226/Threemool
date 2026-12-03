"""Compare a frozen adaptive endpoint with adjacent fixed-quantile policies at equal air."""
import os
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from curves import GRID,ARMS,HERE,ROOT,OUT,MODES,REF
sys.path.insert(0,str(HERE.parent/"e1160"))
from transfer import stats,METRICS

TABLES=Path(os.getenv("E1166_TABLES",HERE))
GRIDS={"full":GRID,"coarse":GRID[~np.isin(GRID,[7.5,12.5])],"line":np.array([20.])}
PAIRS=(("F","F"),("H","H"),("N","N"),("F","H"),("F","N"))


def bracket(points,target):
    hit=np.flatnonzero(points[1:,0]>=target)
    if not len(hit) or target<=0:
        return None
    left=hit[0]
    low,high=points[left:left+2]
    p=(target-low[0])/(high[0]-low[0])
    assert 0<=p<=1
    return left,low+p*(high-low)


def main():
    fixed=[]; adaptive=[]; neutral=[]
    for fit in range(113101,113109):
        with np.load(OUT/f"fit_{fit}.npz") as z, np.load(ROOT/f"e1165/fit_{fit}.npz") as source:
            if fixed: np.testing.assert_array_equal(days,z["day"])
            days=z["day"]
            np.testing.assert_array_equal(days,source["day"])
            assert z["digest"]==source["digest"]
            fixed.append(z["metrics"].reshape(2,3,len(GRID),27,5,4).mean(4))
            adaptive.append(REF.metrics(source["trace"][:,[2,4,6]]).reshape(2,3,27,5,4).mean(3))
            neutral.append(z["neutral"].reshape(2,27,5,4).mean(2))
    weight=stats.weights(days)
    base=np.einsum("bd,wdm->bwm",weight,np.mean(neutral,axis=0))
    def centered(arr,ref):
        d=arr-ref
        d[...,0]*=-100/ref[...,0]
        return d
    f=centered(np.einsum("bd,waqdm->bwaqm",weight,np.mean(fixed,axis=0)),base[:,:,None,None])
    v=centered(np.einsum("bd,wadm->bwam",weight,np.mean(adaptive,axis=0)),base[:,:,None])
    rows=[]; curve_rows=[]; support=[]; verdict={}
    for w,world in enumerate(MODES):
        for a,arm in enumerate(ARMS):
            for i,q in enumerate(GRID):
                for k,key in enumerate(METRICS):
                    curve_rows.append([world,arm,q,key,*stats.summary(f[:,w,a,i,k])])
        for variable,baseline in PAIRS:
            x=v[:,w,ARMS.index(variable)]
            for name,qs in GRIDS.items():
                subset=f[:,w,ARMS.index(baseline)][:,np.isin(GRID,qs)]
                delta=np.full_like(x,np.nan)
                bins=np.full(len(x),-1)
                for b,line in enumerate(subset):
                    match=bracket(np.vstack((np.zeros(4),line)),x[b,0])
                    if match is None:continue
                    left,mixed=match
                    np.testing.assert_allclose(mixed[0],x[b,0],atol=1e-12)
                    bins[b]=left
                    delta[b]=x[b]-mixed
                for k,key in enumerate(("matched_air",*METRICS[1:])):
                    values=np.where(bins>=0,x[:,0],np.nan) if k==0 else delta[:,k]
                    rows.append([world,variable,baseline,name,key,*stats.summary(values)])
                low=np.r_[0.,qs][bins[0]] if bins[0]>=0 else np.nan
                high=qs[bins[0]] if bins[0]>=0 else np.nan
                support.append([world,variable,baseline,name,low,high,int(sum(bins[1:]==0)),int(sum(bins[1:]<0))])
                if variable==baseline=="F" and name=="full":
                    verdict[world]=None if np.any(bins<0) else bool(np.quantile(delta[1:,1],.975)<0)
    TABLES.mkdir(parents=True,exist_ok=True)
    for filename,data,cols in [
        ("curves",curve_rows,["world","arm","q","metric","point","lo","hi","draws"]),
        ("contrasts",rows,["world","adaptive","fixed","grid","metric","point","lo","hi","draws"]),
        ("support",support,["world","adaptive","fixed","grid","lower_q","upper_q","neutral_draws","missing_draws"])]:
        pd.DataFrame(data,columns=cols).to_csv(TABLES/f"{filename}.csv",index=False)
    (TABLES/"verdict.json").write_text(json.dumps(dict(F_advantage=verdict,both=None if None in verdict.values() else all(verdict.values())),indent=2)+"\n")


if __name__=="__main__":
    main()
