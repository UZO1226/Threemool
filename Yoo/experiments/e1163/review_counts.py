"""재표집마다 실현된 감량 횟수와 그 횟수당 부담을 계산한다."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e1160"))
from transfer import ROOT, stats

def main():
    counts, metrics = [], []
    for fit in range(113101,113109):
        with np.load(ROOT/f"e1137/fit_{fit}.npz") as old, np.load(ROOT/f"e1163/fit_{fit}.npz") as new:
            days=new["day"]
            ids=list(zip(old["arm"],old["setting"]))
            flags=old["actions"][[0,2]][:,[ids.index((arm,20)) for arm in ("F","H")],:,1:]
            counts.append(flags.sum(-1).reshape(2,2,27,5).mean(-1))
            path=new["trace"]
            daily=np.stack([path[...,0].sum(-1)/4,path[...,1].mean(-1)],axis=-1)
            metrics.append(daily.reshape(2,5,27,5,2).mean(3))
    weights=stats.weights(days)
    num=np.einsum("bd,sad->bsa",weights,np.mean(counts,axis=0))
    means=np.einsum("bd,wkdm->bwkm",weights,np.mean(metrics,axis=0))
    delta=means[:,:,1:]-means[:,:,:1]
    delta[...,0]*=-100/means[:,:,0:1,0]
    rows=[]
    for w,world in enumerate(("recorded","clock")):
        for a,arm in enumerate(("F","H")):
            selected=delta[:,:,2*a:2*a+2][:,w]
            ratios=selected/num[:,:,a,None]
            for s,schedule in enumerate(("recorded","clock")):
                for key,values in [("cuts",num[:,s,a]),("air_per_cut",ratios[:,s,0]),("nh4_per_cut",ratios[:,s,1])]:
                    rows.append([world,arm,schedule,key,*stats.summary(values)])
            rows.append([world,arm,"clock_minus_recorded","nh4_per_cut",*stats.summary(ratios[:,1,1]-ratios[:,0,1])])
        efficiency=delta[:,w,1,1]/delta[:,w,1,0]-delta[:,w,3,1]/delta[:,w,3,0]
        rows.append([world,"F_minus_H","clock","nh4_per_air_pct",*stats.summary(efficiency)])
    pd.DataFrame(rows,columns=["world","arm","schedule","metric","point","lo","hi","draws"]).to_csv(HERE/"review_counts.csv",index=False)

if __name__=="__main__":
    main()
