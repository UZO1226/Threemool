"""Summarize operating points and common-air comparisons on the same day blocks."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from adaptive import HERE, OUT, ARMS, MODES, REF
sys.path.insert(0,str(HERE.parent/"e1160"))
from transfer import stats, METRICS

TABLES=Path(os.getenv("E1165_TABLES",HERE))


def main():
    daily=[]; rates=[]
    for fit in range(113101,113109):
        with np.load(OUT/f"fit_{fit}.npz") as z:
            if daily: np.testing.assert_array_equal(days,z["day"])
            days=z["day"]
            daily.append(REF.metrics(z["trace"]).reshape(2,7,27,5,4).mean(3))
            rates.append(z["flags"].mean(axis=2))
    v=np.einsum("bd,wadm->bwam",stats.weights(days),np.mean(daily,axis=0))
    d=v-v[:,:,:1]
    d[...,0]*=-100/v[:,:,:1,0]
    rows=[]; pairs=[]; gates={}; advantage={}
    for w,world in enumerate(MODES):
        for a,arm in enumerate(ARMS[1:],1):
            x=d[:,w,a]
            for k,metric in enumerate(METRICS):
                rows.append([world,arm,metric,*stats.summary(x[:,k]),np.quantile(x[1:,k],.95)])
        f=d[:,w,2]
        gates[world]=bool(f[0,0]>=1 and np.quantile(f[1:,0],.025)>0 and np.all(np.quantile(f[1:,1:],.95,axis=0)<=stats.LIMIT))
        for a in [1,4,6]:
            other=d[:,w,a]
            valid=(f[:,0]>0)&(other[:,0]>0)
            common=np.minimum(f[:,0],other[:,0])
            diff=np.full_like(f,np.nan)
            diff[valid]=common[valid,None]*(f[valid]/f[valid,:1]-other[valid]/other[valid,:1])
            for metric,x in zip(("matched_air",*METRICS[1:]),(np.where(valid,common,np.nan),*diff[:,1:].T)):
                pairs.append([world,ARMS[a],metric,*stats.summary(x)])
            if a==1:
                advantage[world]=None if not valid.all() else bool(np.quantile(diff[1:,1],.975)<0)
    TABLES.mkdir(exist_ok=True,parents=True)
    cols=["point","lo","hi","draws"]
    pd.DataFrame(rows,columns=["world","arm","metric",*cols,"upper95"]).to_csv(TABLES/"operating.csv",index=False)
    pd.DataFrame(pairs,columns=["world","F_air_minus","metric",*cols]).to_csv(TABLES/"matched.csv",index=False)
    rate=np.mean(rates,axis=0)
    pd.DataFrame([[w,a,*rate[j,i]] for j,w in enumerate(MODES) for i,a in enumerate(ARMS[1:],1)],
                 columns=["world","arm",*[f"stage{i}" for i in range(1,7)]]).to_csv(TABLES/"rates.csv",index=False)
    (TABLES/"verdict.json").write_text(json.dumps(dict(operating=gates,passes_both=all(gates.values()),
        matched_advantage=advantage,matched_both=(None if None in advantage.values() else all(advantage.values()))),indent=2)+"\n")


if __name__=="__main__":
    main()
