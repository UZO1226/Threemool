"""Date-paired matched-air comparisons and frozen q25 selectivity check."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from recalibrate import HERE,RAW,MODES,prev
from importlib.util import spec_from_file_location,module_from_spec

spec=spec_from_file_location("matched",HERE.parent/"e1121/report.py")
stats=module_from_spec(spec)
spec.loader.exec_module(stats)
TABLES=Path(os.getenv("E1138_TABLES",HERE))


def assess():
    panel=[]; cuts=[]; inside=[]
    for fit in prev.replay.prev.SEEDS:
        with np.load(RAW/f"fit_{fit}.npz") as z:
            days,arms,q=z["day"],z["arm"],z["setting"]
            paths=z["trace"]; choices=z["actions"]
            panel.append(prev.REF.metrics(paths.reshape(-1,135,95,3)).reshape(4,18,27,5,4).mean(3))
            cuts.append(choices.mean(axis=(2,3)))
            inside.append(paths[:,:,:,12:84,0].sum(-1).mean(2)*.25)
    absval=np.einsum("bd,wadk->wbak",stats.weights(days),np.mean(panel,0))
    delta=absval-absval[:,:,:1]
    delta[:,:,:,0]*=-100/absval[:,:,0:1,0]
    freq=np.mean(cuts,0); within=np.mean(inside,0)
    idx={a:np.flatnonzero((arms==a)&(q==(10 if a=="U" else 25))).item() for a in ("U","old","new")}
    operating=[]; contrasts=[]; matched=[]; verdict={}
    for i,w in enumerate(MODES):
        good=True
        for a,k in idx.items():
            air,nh,nmin,dmin=delta[i,0,k]
            saved=absval[i,0,0,0]-absval[i,0,k,0]
            inside_saving=within[i,0]-within[i,k]
            operating.append([w,a,q[k],air,nh,nmin,dmin,nh/air if air>0 else np.nan,
                              saved/inside_saving if inside_saving>0 else np.nan,freq[i,k] if a!="U" else 1.])
        for b in (1.,1.5):
            at={a:stats.crossing(delta[i,:,arms==a,:].transpose(1,0,2),b) for a in idx}
            for a,y in at.items():
                for j,k in enumerate(stats.METRICS):
                    matched.append([w,b,a,k,*stats.summary(y[:,j])])
            for left,right in (("U","old"),("U","new"),("old","new")):
                s=stats.summary(at[left][:,1]-at[right][:,1])
                contrasts.append([w,b,left+"-"+right,*s])
                if (left,right)==("U","new"):
                    good=good and s[3]==399 and s[1]>0
        shift=float(freq[i,idx["new"]]-freq[0,idx["new"]])
        verdict[w]=dict(q25_frequency_shift=shift,frequency_ok=abs(shift)<=.10,
                        both_positive=bool(good),supported=bool(good and abs(shift)<=.10))
    TABLES.mkdir(exist_ok=True,parents=True)
    suffix=["point","lo","hi","valid"]
    for name,rows,cols in (("contrasts",contrasts,["world","budget","contrast",*suffix]),
                          ("matched",matched,["world","budget","arm","metric",*suffix]),
                          ("operating",operating,["world","arm","setting",*stats.METRICS,"nh_per_pct","net_over_inside","cut_fraction"])):
        pd.DataFrame(rows,columns=cols).to_csv(TABLES/(name+".csv"),index=False)
    (TABLES/"verdict.json").write_text(json.dumps(verdict,indent=2)+"\n")
    print(verdict)


if __name__=="__main__":
    assess()
