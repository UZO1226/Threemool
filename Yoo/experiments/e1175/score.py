"""Compare within-day DO rankings while holding the scored dates fixed."""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parent
ROOT=Path("/home/jio/fcsrl_src/results")
OUT=Path(os.environ.get("E1175_OUT",ROOT/"e1175"))
TABLES=Path(os.environ.get("E1175_TABLES",HERE))
spec=importlib.util.spec_from_file_location("calendar_stats",HERE.parent/"e1121/report.py")
stats=importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)


def main():
    with np.load(ROOT/"e1170/dev_raw_113101.npz") as z:
        days=z["day"]
        quality=z["truth"][:,:,2:].max(-1)
    y=quality[:,49:]>2
    paths=[]
    for seed in range(113101,113109):
        with np.load(OUT/f"fit_{seed}.npz") as z:
            np.testing.assert_array_equal(z["day"],days)
            np.testing.assert_array_equal(z["names"],["RR","RF","FR","FF"])
            paths.append(z["do_max"]>2)
    p=np.concatenate(paths,axis=2).mean(2)
    with np.load(ROOT/"e1174/events.npz") as z:
        np.testing.assert_array_equal(z["days"],days)
        np.testing.assert_array_equal(z["target"][:,:,1],y)
        np.testing.assert_array_equal(z["prob"][0,:,:,1],p[0])
    w=stats.weights(days)
    eligible=y.any(1)&(~y).any(1)
    weights=w[:,eligible]
    valid=weights.sum(1)>0
    conditional=np.full_like(weights,np.nan)
    conditional[valid]=weights[valid]/weights[valid].sum(1,keepdims=True)
    rows=[]
    def record(arm,metric,scores):
        estimate=stats.summary(scores)
        rows.append([arm,metric,*estimate])
        return estimate
    noon=quality[:,48:49]
    signals=[*p,np.broadcast_to(noon,y.shape)]
    daily=[]
    for name,signal in zip(("RR","RF","FR","FF","noon"),signals):
        au=np.array([roc_auc_score(target,x) for target,x in zip(y[eligible],signal[eligible])])
        daily.append(au)
        record(name,"within_auc",conditional@au)
        pooled=[]
        for weight in w:
            sample=np.repeat(weight,y.shape[1])
            select=sample>0
            labels=y.ravel()[select]
            pooled.append(roc_auc_score(labels,signal.ravel()[select],sample_weight=sample[select])
                          if np.unique(labels).size==2 else np.nan)
        record(name,"pooled_auc",np.array(pooled))
        probability=(signal>2).astype(float) if name=="noon" else signal
        record(name,"brier",w@((probability-y)**2).mean(1))
        record(name,"minutes",w@(probability.sum(1)*15))
    np.testing.assert_array_equal(daily[-1],np.full(eligible.sum(),.5))
    for i,j,label in ((0,3,"RR-FF"),(0,2,"RR-FR"),(1,3,"RF-FF"),(0,1,"RR-RF"),(2,3,"FR-FF"),(3,4,"FF-noon")):
        point,lo,hi,n=record(label,"within_auc_difference",conditional@(daily[i]-daily[j]))
        if label=="RR-FF":
            decision="recorded_inputs_higher" if lo>0 else "held_inputs_higher" if hi<0 else "unresolved"
    TABLES.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(OUT/"scores.npz",day=days,target=y,prob=p,eligible=eligible,weights=w,daily_auc=daily)
    pd.DataFrame(rows,columns=["comparison","metric","point","lo","hi","draws"]).to_csv(TABLES/"summary.csv",index=False)
    (TABLES/"verdict.json").write_text(json.dumps(dict(primary=decision,eligible=int(eligible.sum()),invalid=int((~valid).sum())),indent=2)+"\n")
    print("Probability replay exact, noon within-day control is 0.5; eligible dates",eligible.sum())


if __name__=="__main__":
    main()
