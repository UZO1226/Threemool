"""Verify probabilities against recorded afternoon NH4 and maximum zone DO."""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

HERE = Path(__file__).resolve().parent
ROOT = Path("/home/jio/fcsrl_src/results")
OUT = Path(os.environ.get("E1174_OUT", ROOT/"e1174"))
TABLES = Path(os.environ.get("E1174_TABLES", HERE))
spec = importlib.util.spec_from_file_location("calendar_stats",HERE.parent/"e1121/report.py")
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)
LIMIT = np.array([4.,2.])
NAMES = ("M","R","P","C")


def channels(x):
    return np.stack([x[...,0],x[...,2:].max(axis=-1)],axis=-1)


def period(name):
    members = []
    for fit in range(113101,113109):
        with np.load(ROOT/f"e1170/{name}_{fit}.npz") as z:
            if members:
                np.testing.assert_array_equal(days,z["day"])
                np.testing.assert_array_equal(truth,z["truth"])
            days,truth = z["day"],z["truth"]
            members.append(channels(z["full"]))
    members = np.concatenate(members,axis=1)
    assert members.shape == (27,40,47,2) and truth.shape == (27,96,5)
    assert np.isfinite(members).all() and np.isfinite(truth).all()
    assert np.all(np.diff(days.astype("datetime64[D]")).astype(int)>0)
    return days,channels(truth[:,48]),channels(truth[:,49:]),members


def predict(noon,members,prior_noon,prior_truth,prior_members):
    residual = prior_truth-prior_members.mean(1)
    increments = prior_truth-prior_noon[:,None]
    corrected = members.mean(1)[:,None]+residual[None]
    analog = noon[:,None,None]+increments[None]
    climate = (prior_truth>LIMIT).mean(0)
    return np.stack([(members>LIMIT).mean(1),(corrected>LIMIT).mean(1),
                     (analog>LIMIT).mean(1),np.broadcast_to(climate,corrected[:,0].shape)])


def main():
    cal_dates,cal_noon,cal_truth,cal_members = period("held")
    days,noon,truth,members = period("dev_raw")
    assert max(cal_dates)<min(days)
    prob = predict(noon,members,cal_noon,cal_truth,cal_members)
    target = truth>LIMIT
    assert prob.shape==(4,27,47,2) and (prob>=0).all() and (prob<=1).all()
    weights = stats.weights(days)
    old = pd.read_csv(HERE.parent/"e1170/daily.csv").query("period=='dev_raw' and arm=='full'")
    rows,classes,checks = [],[],{}
    for j,metric in enumerate(("nh_minutes","do_minutes")):
        observations = target[:,:,j]
        observed_time = 15*observations.sum(1)
        errors = (prob[:,:,:,j]-observations)**2
        scores = errors.mean(2)
        projected = 15*prob[:,:,:,j].sum(2)
        prior = old[old.metric==metric].set_index("day").loc[days]
        np.testing.assert_allclose(projected[0],prior.predicted,atol=1e-12)
        np.testing.assert_array_equal(observed_time,prior.observed)
        def record(label,series):
            point,lo,hi,count = stats.summary(weights@series)
            rows.append([metric,label,point,lo,hi,count])
            return "R_better" if lo>0 else "R_worse" if hi<0 else "unresolved"
        record("observed_minutes",observed_time)
        for i,name in enumerate(NAMES):
            np.testing.assert_allclose(scores[i].mean(),brier_score_loss(observations.ravel(),
                                        prob[i,:,:,j].ravel(),pos_label=True),atol=1e-14)
            record(name+"_brier",scores[i])
            record(name+"_minutes",projected[i])
            record(name+"_minutes_mae",abs(projected[i]-observed_time))
            for positive in (False,True):
                selected = observations==positive
                classes.append([metric,name,int(positive),selected.sum(),selected.any(1).sum(),
                                errors[i][selected].mean() if selected.any() else np.nan])
            if name!="R":
                checks[metric+"/"+name+"_minus_R"] = record(name+"_minus_R",scores[i]-scores[1])
    checks["registered_both"] = all(checks["nh_minutes/"+n+"_minus_R"]=="R_better" for n in ("M","P"))
    OUT.mkdir(exist_ok=True,parents=True)
    TABLES.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(OUT/"events.npz",cal_dates=cal_dates,days=days,weight=weights,target=target,
                        prob=prob,names=NAMES,limits=LIMIT)
    pd.DataFrame(rows,columns=["metric","stat","point","lo","hi","draws"]).to_csv(TABLES/"summary.csv",index=False)
    pd.DataFrame(classes,columns=["metric","arm","positive","steps","days","brier"]).to_csv(TABLES/"classes.csv",index=False)
    (TABLES/"verdict.json").write_text(json.dumps(checks,indent=2)+"\n")
    print("54 distinct ordered dates, 8 fits, 5 members, 47 targets. Original daily minutes and sklearn Brier checks passed.")


if __name__=="__main__":
    main()
