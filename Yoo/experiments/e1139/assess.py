"""Compare frozen curves at fixed net air savings with date-paired uncertainty."""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from periods import ARMS, HERE, PERIODS, RAW, REF, SETTINGS, replay

spec = importlib.util.spec_from_file_location("stats1121", HERE.parent / "e1121/report.py")
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)
TABLES = Path(os.getenv("E1139_TABLES", HERE))


def evaluate():
    matched, contrasts, operating = [], [], []
    decisions = {}
    for period in PERIODS:
        panels, frequencies = [], []
        for fit in replay.prev.SEEDS:
            with np.load(RAW / f"{period}_{fit}.npz") as z:
                if panels:
                    np.testing.assert_array_equal(z["day"], days)
                days = z["day"]
                np.testing.assert_array_equal(z["arm"], ARMS)
                np.testing.assert_array_equal(z["setting"], SETTINGS)
                panels.append(REF.metrics(z["trace"]).reshape(len(ARMS),len(days),5,4).mean(2))
                frequencies.append(z["actions"].mean((1,2)))
        values = np.einsum("bd,adk->bak",stats.weights(days),np.mean(panels,0))
        delta = values - values[:,:1]
        delta[:,:,0] *= -100 / values[:,0:1,0]
        frequency = np.concatenate([np.mean(frequencies,0),np.ones(len(replay.DEPTH))])
        for i, (arm, q) in enumerate(zip(ARMS, SETTINGS)):
            operating.append([period,arm,q,frequency[i],*values[0,i],*delta[0,i]])
        for budget in (1., 1.5):
            at = {arm:stats.crossing(delta[:,ARMS==arm],budget) for arm in ("U","N","F","H")}
            for arm, result in at.items():
                for j, key in enumerate(stats.METRICS):
                    matched.append([period,budget,arm,key,*stats.summary(result[:,j])])
            supported = {}
            for left, right in (("U","N"),("N","F"),("H","F")):
                s = stats.summary(at[left][:,1] - at[right][:,1])
                name = left + "-" + right
                supported[name] = bool(s[3]==399 and s[1]>0 and np.isfinite(s[0]))
                contrasts.append([period,budget,name,*s])
            if budget == 1.:
                limits_ok = bool(np.all(at["F"][0,1:] <= stats.LIMIT))
                decisions[period] = dict(U_N=supported["U-N"], F_limits=limits_ok,
                    F_joint=supported["N-F"] and supported["H-F"] and limits_ok)
    decisions["initial_primary"] = decisions["train"]["U_N"]
    decisions["F_all_periods"] = all(decisions[p]["F_joint"] for p in PERIODS)
    TABLES.mkdir(parents=True,exist_ok=True)
    fields = ["point","lo","hi","valid"]
    for name,rows,columns in [
        ("matched",matched,["period","budget","arm","metric",*fields]),
        ("contrasts",contrasts,["period","budget","contrast",*fields]),
        ("operating",operating,["period","arm","setting","cut_fraction","air_m3","mean_nh",
                                 "minutes_nh","minutes_do",*stats.METRICS])]:
        pd.DataFrame(rows,columns=columns).to_csv(TABLES / f"{name}.csv",index=False)
    (TABLES / "verdict.json").write_text(json.dumps(decisions,indent=2)+"\n")
    print(decisions)


if __name__=="__main__":
    evaluate()
