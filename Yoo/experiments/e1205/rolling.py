"""Evaluate a daily, delayed-label rolling calibration of three locked alarm scores."""
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"e1204"))
from alarm import METHODS, support

OUT = Path(os.getenv("E1205_OUT",support.ROOT/"e1205"))
TABLES = Path(os.getenv("E1205_TABLES",HERE))


def main():
    with np.load(support.ROOT/"e1204/alarms.npz") as z:
        earlier = len(z["d108_days"])
        def joined(key):
            return np.concatenate([z[f"d{p}_{key}"] for p in (108,148)])
        days = joined("days").astype("datetime64[D]")
        score, eligible, event = (joined(k) for k in ("scores","eligible","event"))
        locked = z["thresholds"]
        fixed_alarm = z["d148_alarm"]
    assert (np.diff(days)>np.timedelta64(0,"D")).all()
    eval_days = days[earlier:]
    thresholds,history = [],[]
    for day in eval_days:
        past = (days>=day-np.timedelta64(14,"D")) & (days<day)
        neg = score[past][eligible[past] & ~event[past]]
        cut = np.sort(neg,axis=0)[::-1][len(neg)//10] if len(neg) else locked
        thresholds.append(cut)
        history.append((past.sum(),len(neg)))
    thresholds = np.stack(thresholds)
    flags = score[earlier:]>thresholds[:,None,:]
    np.testing.assert_array_equal(fixed_alarm,score[earlier:]>locked)
    mask, y = eligible[earlier:,:,None], event[earlier:,:,None]
    daily = np.stack([np.stack([(mask & cond).sum(1) for cond in
                                (y & alarm,~y & alarm,y & ~alarm,~y & ~alarm)],axis=-1)
                      for alarm in (fixed_alarm,flags)])
    weights = support.stats.weights(eval_days.astype(str))
    counts = np.einsum("bd,vdmc->vbmc",weights,daily)
    with np.errstate(invalid="ignore"):
        rates = counts[...,:2]/(counts[...,:2]+counts[...,2:])
    diff = 100*(rates[1]-rates[0])
    rows,changes = [],[]
    for j,method in enumerate(METHODS):
        for k,mode in enumerate(("fixed","rolling")):
            tp,fp,fn,tn = daily[k,:,j].sum(0)
            rows.append([method,mode,tp,fp,fn,tn,tp/(tp+fn),fp/(fp+tn),tp/(tp+fp) if tp+fp else np.nan])
        lo,hi = np.nanpercentile(diff[1:,j],[2.5,97.5],axis=0)
        tp0,fp0,fn0,tn0 = daily[0,:,j].sum(0)
        passed = fp*10<=fp+tn and tp>=tp0 and hi[1]<0
        changes.append([method,*diff[0,j],*lo,*hi,*np.isfinite(diff[1:,j]).sum(0),passed])
    OUT.mkdir(exist_ok=True,parents=True)
    TABLES.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(OUT/"daily.npz",days=eval_days.astype(str),thresholds=thresholds,
                        history=np.array(history),flags=flags,daily=daily)
    for name,entries,cols in (
        ("performance",rows,"method mode tp fp fn tn recall fpr precision"),
        ("changes",changes,"method recall_pp fpr_pp recall_lo fpr_lo recall_hi fpr_hi valid_recall valid_fpr passed")):
        frame = pd.DataFrame(entries,columns=cols.split())
        frame.to_csv(TABLES/f"{name}.csv",index=False)
        print(frame.round(4).to_string(index=False))
    print("cutoff min/max",thresholds.min(0),thresholds.max(0))
    print("days/negative windows min/max",np.min(history,0),np.max(history,0))
if __name__=="__main__":
    main()
