"""Paired daily estimates for the afternoon observed quality metrics."""
import importlib.util
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from midday import HERE, ROOT, OUT, TABLES, FITS

spec=importlib.util.spec_from_file_location("calendar_stats",HERE.parent/"e1121/report.py")
stats=importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)
METRICS=("mean_nh","nh_minutes","do_minutes")


def outcomes(x):
    return np.stack([x[...,0].mean(-1),15*(x[...,0]>4).sum(-1),
                     15*(x[...,2:].max(-1)>2).sum(-1)],axis=-1)


def main():
    with np.load(ROOT/"e1122/train_0.npz") as z:
        train_days=z["day"]
        train=z["state"]
        assert len(train_days)==81
        shift=(train[:,49:,0]-train[:,48:49,0]).mean(0)
    summary=[]; daily=[]; by_fit=[]; verdict={}
    for period in ("held","dev_raw"):
        runs=[]; whole=[]
        for fit in FITS:
            with np.load(OUT/f"{period}_{fit}.npz") as z:
                if runs:
                    np.testing.assert_array_equal(days,z["day"])
                    np.testing.assert_array_equal(truth,z["truth"])
                days,truth=z["day"],z["truth"]
                runs.append([outcomes(z["morning"][:,:,48:]).mean(1),outcomes(z["single"]).mean(1),
                             outcomes(z["full"]).mean(1)])
                whole.append(z["morning"][:,:,:,0].mean((1,2)))
            for i,arm in enumerate(("morning","single","full")):
                by_fit.append([period,fit,arm,np.abs(runs[-1][i][:,0]-truth[:,49:,0].mean(1)).mean()])
        assert max(train_days)<min(days)
        w=stats.weights(days)
        def record(metric,name,value):
            point,lo,hi,count=stats.summary(w@value)
            summary.append([period,metric,name,point,lo,hi,count])
            return ("insufficient" if count!=399 else "positive" if lo>0 else "negative" if hi<0 else "unresolved")
        obs=outcomes(truth[:,49:])
        preds=dict(zip(("morning","single","full"),np.mean(runs,axis=0)))
        base=truth[:,48,0]
        for j,key in enumerate(METRICS):
            observed=obs[:,j]
            methods={k:p[:,j] for k,p in preds.items()}
            if j==0:
                methods.update(persist=base,profile=(base[:,None]+shift).mean(1))
            errors={}
            record(key,"observed",observed)
            for arm,pred in methods.items():
                errors[arm]=abs(pred-observed)
                record(key,arm+"_mae",errors[arm]);record(key,arm+"_bias",pred-observed)
                rank=spearmanr(pred,observed).statistic
                for day,y,yhat in zip(days,observed,pred):
                    daily.append([period,day,key,arm,y,yhat,rank])
            for arm in methods:
                if arm=="full":continue
                label=record(key,arm+"_minus_full",errors[arm]-errors["full"])
                if key=="mean_nh":
                    verdict[f"{period}/{arm}_minus_full"]=label
        target=truth[:,1:,0].mean(1)
        pred=np.mean(whole,axis=0)
        record("day_mean_nh","morning_mae",abs(pred-target))
        record("day_mean_nh","morning_bias",pred-target)
        for day,y,yhat in zip(days,target,pred):
            daily.append([period,day,"day_mean_nh","morning",y,yhat,spearmanr(pred,target).statistic])
    TABLES.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(summary,columns=["period","metric","stat","point","lo","hi","draws"]).to_csv(TABLES/"summary.csv",index=False)
    pd.DataFrame(daily,columns=["period","day","metric","arm","observed","predicted","period_rank"]).to_csv(TABLES/"daily.csv",index=False)
    pd.DataFrame(by_fit,columns=["period","fit","arm","nh_mae"]).to_csv(TABLES/"fits.csv",index=False)
    (TABLES/"verdict.json").write_text(json.dumps(verdict,indent=2)+"\n")


if __name__=="__main__":
    main()
