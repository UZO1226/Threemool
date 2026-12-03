"""Integrate signed increment differences into an afternoon mean level error."""
import importlib.util
import json
import numpy as np
import pandas as pd
from drift import HERE, OUT, TABLES, FITS

spec=importlib.util.spec_from_file_location("calendar_stats",HERE.parent/"e1121/report.py")
stats=importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)
COLUMNS=("total","local","propagation","nh_input","other_inputs","local_minus_propagation")


def components(steps):
    measured,nh_only,others_only,predicted,actual,error=np.moveaxis(steps,-1,0)
    weight=np.arange(47,0,-1)/47
    local=(measured-actual)@weight
    propagated=(predicted-measured)@weight
    nh=(nh_only-measured+predicted-others_only)@weight/2
    other=(others_only-measured+predicted-nh_only)@weight/2
    total=error.mean(-1)
    np.testing.assert_allclose(local+propagated,total,atol=1e-12,rtol=0)
    np.testing.assert_allclose(nh+other,propagated,atol=1e-12,rtol=0)
    return np.stack([total,local,propagated,nh,other,local-propagated],axis=-1)


def main():
    summary=[];daily=[];individual=[];verdict={}
    for period in ("train","held","dev_raw"):
        panel=[]
        for fit in FITS:
            with np.load(OUT/f"{period}_{fit}.npz") as z:
                dates=z["day"]
                if panel:np.testing.assert_array_equal(days,dates)
                days=dates
                metrics=components(z["step"]).mean(1)
            panel.append(metrics)
            individual.append([period,fit,*metrics.mean(0)])
        points=np.mean(panel,axis=0)
        daily.extend([period,d,*row] for d,row in zip(days,points))
        for j,k in enumerate(COLUMNS):
            point,lo,hi,n=stats.summary(stats.weights(days)@points[:,j])
            summary.append([period,k,point,lo,hi,n])
            if period=="dev_raw" and k in ("local","propagation"):
                verdict[k]=("insufficient" if n!=399 else "downward" if hi<0 else "upward" if lo>0 else "unresolved")
    TABLES.mkdir(exist_ok=True,parents=True)
    for file,rows,cols in [("summary",summary,["period","term","point","lo","hi","draws"]),
                           ("daily",daily,["period","day",*COLUMNS]),
                           ("fits",individual,["period","fit",*COLUMNS])]:
        pd.DataFrame(rows,columns=cols).to_csv(TABLES/f"{file}.csv",index=False)
    (TABLES/"verdict.json").write_text(json.dumps(verdict,indent=2)+"\n")


if __name__=="__main__":
    main()
