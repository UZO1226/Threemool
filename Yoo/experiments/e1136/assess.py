"""Matched-air contrasts for forecast influent and forecast allocation."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

from inflow import HERE, RAW, base, masked
from importlib.util import spec_from_file_location, module_from_spec

spec=spec_from_file_location("matched_air",HERE.parent/"e1121/report.py")
stats=module_from_spec(spec)
spec.loader.exec_module(stats)
TABLES=Path(os.getenv("E1136_TABLES",HERE))
ARMS=("N",*masked.MODES,"z_persist","z_clock")


def panels():
    values=[]
    for fit in base.previous.prev.SEEDS:
        with np.load(RAW/f"eval_{fit}.npz") as z,np.load(base.ROOT/f"e1135/eval_{fit}.npz") as old,np.load(base.ROOT/f"e1131/dev_{fit}.npz") as ref:
            days=z["day"]
            for other in (old,ref):
                np.testing.assert_array_equal(days,other["day"])
            np.testing.assert_array_equal(z["quantiles"],old["quantiles"])
            np.testing.assert_array_equal(old["modes"],masked.MODES)
            np.testing.assert_array_equal(z["modes"],["persist","clock"])
            ref_values=ref["metrics"][np.isin(ref["arm"],["B","N"])]
            traces=np.concatenate((old["trace"],z["trace"])).reshape(30,135,95,3)
            v=np.concatenate((ref_values,base.REF.metrics(traces)))
            values.append(v.reshape(36,27,5,4).mean(axis=2))
    return days,np.stack(values)


def run():
    days,v=panels()
    values=np.einsum("bd,rdk->brk",stats.weights(days),v.mean(axis=0))
    delta=values-values[:,:1]
    delta[:,:,0]*=-100/values[:,0,0,None]
    metrics=[]; contrasts=[]
    old=pd.read_csv(HERE.parent/"e1135/operating.csv").set_index(["arm","budget","metric"])
    for budget in (1.,1.5):
        matched={}
        for i,arm in enumerate(ARMS):
            result=stats.crossing(delta[:,1+5*i:6+5*i],budget)
            matched[arm]=result[:,1]
            for j,metric in enumerate(stats.METRICS):
                summary=stats.summary(result[:,j])
                metrics.append([arm,budget,metric,*summary])
                if arm in ("N",*masked.MODES):
                    np.testing.assert_allclose(summary,old.loc[(arm,budget,metric)].to_numpy(float),atol=1e-9)
        for mode in ("persist","clock"):
            new=matched["z_"+mode]
            effect=matched[mode]-new
            for label,x in {"N_minus_new":matched["N"]-new,"new_minus_full":new-matched["full"],
                            "both_masked_minus_new":effect,"interaction":matched["share"]-matched["full"]-effect}.items():
                contrasts.append([mode,budget,label,*stats.summary(x)])
    TABLES.mkdir(parents=True,exist_ok=True)
    cols=["point","lo","hi","valid"]
    pd.DataFrame(metrics,columns=["arm","budget","metric",*cols]).to_csv(TABLES/"operating.csv",index=False)
    pd.DataFrame(contrasts,columns=["mode","budget","contrast",*cols]).to_csv(TABLES/"contrasts.csv",index=False)


if __name__=="__main__":
    run()
