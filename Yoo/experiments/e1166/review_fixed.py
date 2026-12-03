"""Compare the three fixed curves at identical savings in each date resample."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e1160"))
from transfer import ROOT,stats,METRICS


def summarize(raw,neutral,days):
    w=stats.weights(days)
    base=np.einsum("bd,wdm->bwm",w,neutral)
    value=np.einsum("bd,waqdm->bwaqm",w,raw)-base[:,:,None,None]
    value[...,0]*=-100/base[:,:,None,None,0]
    return value


def main():
    all_m=[]; all_b=[]
    for fit in range(113101,113109):
        with np.load(ROOT/f"e1166/fit_{fit}.npz") as z:
            days=z["day"]; qs=z["q"]
            all_m.append(z["metrics"].reshape(2,3,len(qs),27,5,4).mean(4))
            all_b.append(z["neutral"].reshape(2,27,5,4).mean(2))
    value=summarize(np.mean(all_m,0),np.mean(all_b,0),days)
    ratios=[]; rows=[]
    for j,world in enumerate(("recorded","clock")):
        for a,arm in enumerate(("F","H","N")):
            for k,q in enumerate(qs):
                v=value[:,j,a,k]
                ratios.append([world,arm,q,*stats.summary(v[:,1]/v[:,0])])
        for budget in (.6,.9):
            paths=[stats.crossing(value[:,j,a],budget) for a in range(3)]
            for a,b,label in [(0,2,"F-N"),(1,2,"H-N"),(0,1,"F-H")]:
                for k,key in enumerate(METRICS[1:],1):
                    rows.append([world,budget,label,key,*stats.summary(paths[a][:,k]-paths[b][:,k])])
    pd.DataFrame(rows,columns=["world","air_pct","pair","metric","point","lo","hi","draws"]).to_csv(HERE/"review_fixed.csv",index=False)
    pd.DataFrame(ratios,columns=["world","arm","q","point","lo","hi","draws"]).to_csv(HERE/"review_ratios.csv",index=False)


if __name__=="__main__":
    main()
