"""Replay the NH4-only quantile rules from archived decision states, without simulation."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e1160"))
from transfer import ROOT,stats

GRID=np.array([2.5,5,7.5,10,12.5,15,20,25,35])


def main():
    panels=[]
    means=[]
    with np.load(ROOT/"e1165/cal.npz") as cal, np.load(ROOT/"e1116/calibration.npz") as old:
        cuts=np.quantile(cal["score"][2],GRID/100,axis=-1)
        level=old["nh4"]
        air=cal["air"]
    for fit in range(113101,113109):
        with np.load(ROOT/f"e1156/run_4_{fit}.npz") as lib,np.load(ROOT/f"e1165/fit_{fit}.npz") as run:
            days=lib["day"]
            np.testing.assert_array_equal(days,run["day"])
            state,library=lib["state"],lib["library"]
            codes=np.zeros((len(GRID),135),int)
            episodes=np.arange(135)
            for j in range(6):
                v=state[j,codes,episodes]
                rank=(np.searchsorted(level[j],v,"left")+np.searchsorted(level[j],v,"right"))/(2*len(level[j]))
                codes+=(rank<=cuts[:,j,None])*(1<<j)
            np.testing.assert_array_equal(codes[[6,7,8]],lib["n"][:3])
            paths=run["trace"][0,[2,6]]
            adaptive=np.stack([paths[...,0].sum(-1)/4,paths[...,1].mean(-1)],axis=-1)
            value=np.concatenate([library[0:1,:,:2],library[codes,episodes,:2],adaptive])
            panels.append(value.reshape(-1,27,5,2).mean(2))
            flow=run["prev_air_norm"][:,2]
            means.append(.4*(np.searchsorted(air,flow,"left")+np.searchsorted(air,flow,"right"))/(2*len(air)))
    v=np.einsum("bd,adm->bam",stats.weights(days),np.mean(panels,axis=0))
    d=v-v[:,:1]
    d[...,0]*=-100/v[:,:1,0]
    rows=[]
    for i,q in enumerate(GRID,1):
        for label,x in [("saving",d[:,i,0]),("nh4",d[:,i,1]),("nh4_per_pct",d[:,i,1]/d[:,i,0])]:
            rows.append([str(q),label,*stats.summary(x)])
    for arm,i in [("F_air",-2),("N_air",-1)]:
        delta=[]
        for row in d:
            target=row[i,0]
            idx=np.flatnonzero(row[1:1+len(GRID),0]>=target)
            if target<=0 or not len(idx):
                delta.append(np.nan)
                continue
            hi=1+idx[0]
            low,high=row[hi-1:hi+1]
            nh=low[1]+(target-low[0])*(high[1]-low[1])/(high[0]-low[0])
            delta.append(row[i,1]-nh)
        rows.append([arm,"minus_curve_nh4",*stats.summary(np.array(delta))])
    pd.DataFrame(rows,columns=["setting","metric","point","lo","hi","draws"]).to_csv(HERE/"review_curve.csv",index=False)
    print("Mean allowed F quantiles in recorded and clock:",np.mean(means,axis=(0,2,3)))

if __name__=="__main__":
    main()
