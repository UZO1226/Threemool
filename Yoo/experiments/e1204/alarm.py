"""Lock alarm thresholds on earlier non-event windows and evaluate later incident DO."""
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e1182"))
import support

OUT = Path(os.getenv("E1204_OUT",support.ROOT/"e1204"))
TABLES = Path(os.getenv("E1204_TABLES",HERE))
METHODS = ("regressor","current_do","previous_air")


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    TABLES.mkdir(exist_ok=True,parents=True)
    rows,contrasts,raw = [],[],{}
    for period in (108,148):
        with np.load(support.ROOT/f"e1203/d{period}_fit108.npz") as z:
            days = z["days"]
            eligible = z["simple"][2,...,1]==0
            event = z["truth"][...,1]>0
            scores = np.stack([z["pred"][...,1].mean(0),z["x"][...,2:5].max(-1),9000*z["x"][...,10]],axis=-1)
        if period==108:
            negatives = np.sort(scores[eligible & ~event],axis=0)[::-1]
            thresholds = negatives[len(negatives)//10].copy()
        alarm = scores>thresholds
        daily = []
        for i,name in enumerate(METHODS):
            pred = alarm[:,:,i]
            counts = np.column_stack([(eligible & condition).sum(1) for condition in
                                      (event & pred,~event & pred,event & ~pred,~event & ~pred)])
            tp,fp,fn,tn = counts.sum(0)
            assert period!=108 or fp*10<=fp+tn
            auc = roc_auc_score(event[eligible],scores[:,:,i][eligible])
            rows.append([period,name,thresholds[i],tp,fp,fn,tn,tp/(tp+fn),fp/(fp+tn),
                         tp/(tp+fp) if tp+fp else np.nan,auc])
            daily.append(counts)
        daily = np.stack(daily,axis=1)
        if period==148:
            weighted = np.einsum("bd,dmc->bmc",support.stats.weights(days),daily)
            tp,fp,fn,tn = np.moveaxis(weighted,2,0)
            with np.errstate(invalid="ignore"):
                rates = np.stack([tp/(tp+fn),fp/(fp+tn)],axis=-1)
            for j in (1,2):
                difference = 100*(rates[:,0]-rates[:,j])
                limits = np.nanpercentile(difference[1:],[2.5,97.5],axis=0)
                valid = np.isfinite(difference[1:]).sum(0)
                contrasts.append([METHODS[j],*difference[0],*limits[0],*limits[1],*valid,
                                  bool(limits[0,0]>0 and limits[1,1]<=0)])
        for key,value in dict(days=days,eligible=eligible,event=event,scores=scores,alarm=alarm,
                              daily=daily).items():
            raw[f"d{period}_{key}"]=value
    np.savez_compressed(OUT/"alarms.npz",thresholds=thresholds,**raw)
    for name,entries,cols in (
            ("performance",rows,"period method threshold tp fp fn tn recall fpr precision auc"),
            ("comparison",contrasts,"baseline recall_pp fpr_pp recall_lo fpr_lo recall_hi fpr_hi valid_recall valid_fpr passed")):
        df = pd.DataFrame(entries,columns=cols.split())
        df.to_csv(TABLES/f"{name}.csv",index=False)
        print(df.round(4).to_string(index=False))
if __name__=="__main__":
    main()
