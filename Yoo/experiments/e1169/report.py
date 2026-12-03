"""Day-level accuracy of second-day measured violation burdens."""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from carry import FITS, HERE, OUT, ROOT

TABLES = Path(os.environ.get("E1169_TABLES",HERE))
spec = importlib.util.spec_from_file_location("calendar_stats",HERE.parent/"e1121/report.py")
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)


def metrics(path):
    return np.stack([15*(path[...,0]>4).sum(-1),15*(path[...,2:].max(-1)>2).sum(-1),
                     path[...,0].mean(-1)],axis=-1)


def main():
    with np.load(ROOT/"e1122/train_0.npz") as z:
        assert len(z["day"])==81
        baseline = metrics(z["state"][:,1:]).mean(0)
    summary,individual,daily,verdict = [],[],[],{}
    for period in ("held","dev_raw"):
        preds = []
        for fit in FITS:
            with np.load(OUT/f"{period}_{fit}.npz") as z:
                day, truth = z["day"], metrics(z["truth"][:,1:])
                if preds:
                    np.testing.assert_array_equal(day,dates)
                    np.testing.assert_array_equal(truth,observed)
                dates, observed = day, truth
                preds.append(np.stack([metrics(z[k]).mean(1) for k in ("carry","reset")]))
            for i,arm in enumerate(("carry","reset")):
                individual.append([period,fit,arm,*np.abs(preds[-1][i]-observed).mean(0)])
        carry,reset = np.mean(preds,axis=0)
        w = stats.weights(dates)
        assert w.shape==(400,len(dates))
        for j,key in enumerate(("nh_minutes","do_minutes","mean_nh")):
            obs = observed[:,j]
            signed = np.stack([baseline[j]-obs,carry[:,j]-obs,reset[:,j]-obs])
            clock_err,carry_err,reset_err = np.abs(signed)
            for name, values in [("observed",obs),("clock_bias",signed[0]),("carry_bias",signed[1]),
                                 ("reset_bias",signed[2]),("clock_mae",clock_err),("carry_mae",carry_err),
                                 ("reset_mae",reset_err),("clock_minus_carry",clock_err-carry_err),
                                 ("carry_minus_reset",carry_err-reset_err)]:
                point,lo,hi,count = stats.summary(w@values)
                summary.append([period,key,name,point,lo,hi,count])
                if name in ("clock_minus_carry","carry_minus_reset"):
                    verdict[f"{period}/{key}/{name}"] = ("insufficient" if count!=399 else "positive" if lo>0
                                                         else "negative" if hi<0 else "unresolved")
            for i,d in enumerate(dates):
                daily.append([period,d,key,obs[i],baseline[j],carry[i,j],reset[i,j]])
    TABLES.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(summary,columns=["period","metric","quantity","point","lo","hi","draws"]).to_csv(TABLES/"summary.csv",index=False)
    pd.DataFrame(individual,columns=["period","fit","arm","nh_minutes","do_minutes","mean_nh"]).to_csv(TABLES/"fits.csv",index=False)
    pd.DataFrame(daily,columns=["period","day","metric","observed","clock","carry","reset"]).to_csv(TABLES/"daily.csv",index=False)
    (TABLES/"verdict.json").write_text(json.dumps(verdict,indent=2)+"\n")


if __name__=="__main__":
    main()
